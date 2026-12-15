#!/usr/bin/env python3
"""SONIC deploy hand-over patch v4 ("hold + shadow + torque fade"), on top of standing-start patch v3.
  apply_handover_patch.py PATH/g1_deploy_onnx_ref.cpp [--check]
Anchor-based (each anchor must occur exactly once, else nothing is written), so it applies to the sim copy (with the stop-gate
patch) and to the robot copy (v3 only). Idempotent: refuses a file that already has "handover patch v4".

Behaviour, ONLY when SONIC_HANDOVER_HOLD=1 (unset = byte-identical command stream to v3):
  gate wait : a READER on rt/lowcmd keeps the last command of the get-up runner (the deploy still WRITES nothing).
  gate      : the runner stops, touches the gate. The deploy validates the runner's last command (age < 150 ms, CRC, mode 1,
              finite, 0<=kp<=500, 0<=kd<=50, |tau|<=30, |q_cmd - q_meas|<=0.6 rad on all 29 motors); any failure -> exit 3 with
              NO command sent (the runner takes back over after its silence limit, as with every v3 refusal).
  INIT      : 2 ticks (40 ms) re-publishing exactly that command (same q, kp, kd: the motors see no change), no ramp, no SONIC gains.
  CONTROL   : the policy runs from the first tick. For SONIC_HANDOVER_SHADOW_S (default 0.3 s) its output is NOT sent (the held
              command still is): the observation / last-action history fills from the still robot. Then the policy command goes out
              at SONIC's own gains plus a feed-forward torque  w(t) * r,  r = tau_hold - tau_policy at the switch tick (so the joint
              torque is continuous at the gain switch), w: 1 -> 0 (smoothstep) over SONIC_HANDOVER_FADE_S (default 1.0 s; 0 = no torque fade).
One writer: unchanged (first write after the gate). The held command carries +1e-6 Nm on motor 28 so its CRC differs from the
runner's own (the runner detects SONIC's first rt/lowcmd by a CRC it did not send)."""
import sys
MARK = "handover patch v4"
EDITS = []
def E(anchor, new, where="after"): EDITS.append((anchor, new, where))


E("    double ss_gate_timeout_ = 0.0;     // SONIC_START_GATE_TIMEOUT_S (0 = none)\n", r'''    // [handover patch v4] SONIC_HANDOVER_HOLD=1: hold the get-up runner's last rt/lowcmd, shadow-run the policy, torque-fade. See night/fable.
    bool ho_enabled_ = false;
    double ho_shadow_s_ = 0.3;         // SONIC_HANDOVER_SHADOW_S (0.1 .. 1)
    double ho_fade_s_ = 1.0;           // SONIC_HANDOVER_FADE_S   (0 .. 5)
    static constexpr double HO_INIT_S = 0.04;
    ChannelSubscriberPtr<LowCmd_> ho_cmd_subscriber_;
    std::mutex ho_mu_;
    std::atomic<bool> ho_listen_{false};
    bool ho_have_ = false;
    LowCmd_ ho_last_;
    std::chrono::steady_clock::time_point ho_last_t_;
    MotorCommand ho_hold_;
    bool ho_hold_ok_ = false;          // true from the capture to the end of the fade
    int ho_tick_ = 0;
    std::array<double, G1_NUM_MOTOR> ho_resid_{};
    void HoLowCmdHandler(const void* message) {
      if (!ho_listen_.load()) return;  // after the gate our own commands arrive here: ignored
      std::lock_guard<std::mutex> lk(ho_mu_);
      ho_last_ = *(const LowCmd_*)message;
      ho_last_t_ = std::chrono::steady_clock::now();
      ho_have_ = true;
    }
    // "" and ho_hold_ filled, or the reason the runner's last command cannot be held.
    std::string HoCapture() {
      std::lock_guard<std::mutex> lk(ho_mu_);
      if (!ho_have_) return "no rt/lowcmd from the get-up runner was seen before the gate";
      auto age = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ho_last_t_).count();
      if (age > 150) return "the runner's last rt/lowcmd is " + std::to_string(age) + " ms old (limit 150)";
      if (!disable_crc_check_ && ho_last_.crc() != Crc32Core((uint32_t*)&ho_last_, (sizeof(LowCmd_) >> 2) - 1))
        return "the runner's last rt/lowcmd has a bad CRC";
      for (int i = 0; i < G1_NUM_MOTOR; i++) {
        const auto& m = ho_last_.motor_cmd().at(i);
        double q = m.q(), dq = m.dq(), kp = m.kp(), kd = m.kd(), tau = m.tau();
        bool ok = m.mode() == 1 && std::isfinite(q) && std::isfinite(dq) && std::isfinite(kp) && std::isfinite(kd) && std::isfinite(tau) &&
                  kp >= 0.0 && kp <= 500.0 && kd >= 0.0 && kd <= 50.0 && std::abs(tau) <= 30.0 && std::abs(dq) <= 1.0 &&
                  std::abs(q - init_q_[i]) <= 0.6;
        if (!ok)
          return "motor " + std::to_string(i) + " of the runner's last command is out of range (mode " + std::to_string((int)m.mode()) +
                 " q " + std::to_string(q) + " measured " + std::to_string(init_q_[i]) + " kp " + std::to_string(kp) + " kd " +
                 std::to_string(kd) + " tau " + std::to_string(tau) + ")";
        ho_hold_.q_target.at(i) = static_cast<float>(q);
        ho_hold_.dq_target.at(i) = static_cast<float>(dq);
        ho_hold_.kp.at(i) = static_cast<float>(kp);
        ho_hold_.kd.at(i) = static_cast<float>(kd);
        ho_hold_.tau_ff.at(i) = static_cast<float>(tau);
      }
      ho_hold_.tau_ff.at(G1_NUM_MOTOR - 1) += 1e-6f;  // CRC of our copy != CRC of the runner's message (same motor behaviour)
      return "";
    }
    // CONTROL, called on every policy command before it is stored: shadow ticks send the held command, then the torque fade.
    void HoShape(MotorCommand& mc) {
      const int n_shadow = static_cast<int>(std::lround(ho_shadow_s_ / control_dt_));
      const int n_fade = static_cast<int>(std::lround(ho_fade_s_ / control_dt_));
      const int k = ho_tick_++;
      if (k < n_shadow) { mc = ho_hold_; return; }
      if (k == n_shadow) {
        auto ls = low_state_buffer_.GetDataWithTime().data;
        double worst = 0.0; int wj = 0; bool clamped = false;
        for (int i = 0; i < G1_NUM_MOTOR; i++) {
          const double q = ls ? static_cast<double>(ls->motor_state()[i].q()) : init_q_[i];
          const double tau_hold = ho_hold_.kp.at(i) * (ho_hold_.q_target.at(i) - q) + ho_hold_.tau_ff.at(i);
          const double tau_pol = mc.kp.at(i) * (mc.q_target.at(i) - q) + mc.tau_ff.at(i);
          const double lim = i < 12 ? 50.0 : (i < 15 ? 25.0 : 8.0);
          double r = n_fade > 0 ? tau_hold - tau_pol : 0.0;
          if (!std::isfinite(r)) r = 0.0;
          if (std::abs(r) > lim) { clamped = true; r = std::clamp(r, -lim, lim); }
          ho_resid_[i] = r;
          if (std::abs(r) > worst) { worst = std::abs(r); wj = i; }
        }
        std::cout << "[handover] policy output live after " << n_shadow << " shadow ticks; torque fade " << ho_fade_s_
                  << " s, largest residual " << worst << " Nm (motor " << wj << ")" << (clamped ? " CLAMPED" : "") << std::endl;
      }
      const double x = n_fade > 0 ? static_cast<double>(k - n_shadow) / n_fade : 1.0;
      if (x >= 1.0) {
        ho_hold_ok_ = false;
        std::cout << "[handover] done: SONIC's own command only" << std::endl;
        return;
      }
      const double w = 1.0 - x * x * (3.0 - 2.0 * x);
      for (int i = 0; i < G1_NUM_MOTOR; i++) mc.tau_ff.at(i) += static_cast<float>(w * ho_resid_[i]);
    }
''')

E('''        std::cout << "[standing-start] mode: " << (standing_start_ ?''', r'''        if (const char* ho = std::getenv("SONIC_HANDOVER_HOLD")) {  // [handover patch v4]
          if (std::string(ho) != "1") SsFail(2, std::string("invalid SONIC_HANDOVER_HOLD='") + ho + "' (need 1 or unset)");
          if (!gate || !standing_start_) SsFail(2, "SONIC_HANDOVER_HOLD needs SONIC_START_GATE_FILE and SONIC_STANDING_START_RAMP_S");
          auto num = [this](const char* name, double def, double lo, double hi) {
            const char* s = std::getenv(name);
            if (!s) return def;
            char* e = nullptr;
            double v = std::strtod(s, &e);
            if (e == s || *e != '\0' || !std::isfinite(v) || v < lo || v > hi)
              SsFail(2, std::string("invalid ") + name + "='" + s + "' (need " + std::to_string(lo) + " .. " + std::to_string(hi) + ")");
            return v;
          };
          ho_shadow_s_ = num("SONIC_HANDOVER_SHADOW_S", 0.3, 0.1, 1.0);
          ho_fade_s_ = num("SONIC_HANDOVER_FADE_S", 1.0, 0.0, 5.0);
          ho_enabled_ = true;
          std::cout << "[handover] v4 on: hold the runner's last rt/lowcmd, shadow " << ho_shadow_s_ << " s, torque fade " << ho_fade_s_
                    << " s (the INIT ramp value above is not used for motion)" << std::endl;
        }
''', "before")

E('''      lowstate_subscriber_->InitChannel(std::bind(&G1Deploy::LowStateHandler, this, std::placeholders::_1), 1);
''', '''      if (ho_enabled_) {  // [handover patch v4] a READER on rt/lowcmd (the runner's last command); nothing is written before the gate
        ho_listen_.store(true);
        ho_cmd_subscriber_.reset(new ChannelSubscriber<LowCmd_>(HG_CMD_TOPIC));
        ho_cmd_subscriber_->InitChannel(std::bind(&G1Deploy::HoLowCmdHandler, this, std::placeholders::_1), 1);
      }
''')

E('''        init_q_captured_ = true;
''', '''        if (ho_enabled_) {  // [handover patch v4]
          ho_listen_.store(false);
          std::string why = HoCapture();
          if (!why.empty()) SsFail(3, "handover hold: " + why);
          ho_hold_ok_ = true;
          std::cout << "[handover] holding the runner's last command (knee kp " << ho_hold_.kp.at(3) << ", ankle kp " << ho_hold_.kp.at(4)
                    << ", waist kp " << ho_hold_.kp.at(14) << ")" << std::endl;
        }
''')

E('''      time_ += control_dt_;
      if (time_ < duration_) {
        for (int i = 0; i < G1_NUM_MOTOR; i++) {
          double ratio = std::clamp(time_ / duration_, 0.0, 1.0);''', '''      if (ho_enabled_ && ho_hold_ok_) {  // [handover patch v4] INIT = re-publish the held command for HO_INIT_S, no ramp
        time_ += control_dt_;
        if (time_ >= HO_INIT_S) {
          program_state_ = ProgramState::WAIT_FOR_CONTROL;
          std::cout << "Init Done" << std::endl;
        }
        motor_command_buffer_.SetData(ho_hold_);
        return true;
      }
''', "before")

E('''      apply_motor_gain_scales(motor_gain_scales_, motor_command_tmp);
      motor_command_buffer_.SetData(motor_command_tmp);
      return true;''', '''      apply_motor_gain_scales(motor_gain_scales_, motor_command_tmp);
      if (ho_enabled_ && ho_hold_ok_) HoShape(motor_command_tmp);  // [handover patch v4]
      motor_command_buffer_.SetData(motor_command_tmp);
      return true;''', "replace")

def main():
    path = sys.argv[1]
    src = open(path).read()
    if MARK in src:
        sys.exit(f"{path}: already has '{MARK}'")
    if "standing-start patch v3" not in src:
        sys.exit(f"{path}: standing-start patch v3 not found; apply v3 first")
    out = src
    for anchor, new, where in EDITS:
        n = out.count(anchor)
        if n != 1:
            sys.exit(f"anchor found {n} times (need 1), nothing written:\n{anchor[:200]}")
        rep = {"after": anchor + new, "before": new + anchor, "replace": new}[where]
        out = out.replace(anchor, rep)
    if "--check" in sys.argv:
        print("all anchors found once; not written"); return
    open(path, "w").write(out)
    print(f"patched {path}: {len(EDITS)} edits")
main()

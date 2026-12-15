"""Apply the standing-start edit, version 3 (FAIL-CLOSED, after the Sonnet review of v2), to g1_deploy_onnx_ref.cpp.
Usage: apply_standing_start_v3.py FILE

Behaviour (env vars):
  SONIC_STANDING_START_RAMP_S=<0.5..3>  INIT ramp from the joint angles captured ONCE (for a STANDING robot).
  SONIC_START_GATE_FILE=<path>          load everything, then send NOTHING until <path> is touched after the 'loaded' line.
                                        Requires SONIC_STANDING_START_RAMP_S.
  SONIC_START_GATE_TIMEOUT_S=<s>        optional: exit (nothing sent) if the gate is not opened in time.
- All variables are parsed and validated at the TOP of the constructor (before DDS, MotionSwitcher, model loading) and echoed
  in one '[standing-start] config:' line plus a '[standing-start] mode:' line. Errors exit with code 2 at once, nothing sent.
- While waiting at the gate the deploy checks the pose continuously (newest rt/lowstate: younger than 50 ms, finite, every
  joint within 1 rad of the default angles) and writes 'pose-ok' / 'pose-bad: ...' to <gate>.status whenever that changes.
  The runner must see 'pose-ok' before it stops holding the robot and touches the gate.
- When the gate opens, the newest sample is used (a stale sample is retried for at most 20 ms; a joint error never). If it is bad, the deploy exits with code 3, nothing sent:
  the runner must keep or resume holding the robot (choice documented in PROTOCOL.md).
- After a good capture, InitControl() runs once synchronously, so the first command is ready before the writer thread starts.
- <gate>.status lines: config-error / loaded / pose-ok / pose-bad / refused / open.
- Without any variable: stock behaviour.
"""
import sys
p = sys.argv[1]
s = open(p).read()
assert "standing-start" not in s, "already applied"

a = "#include <cmath>\n"
assert s.count(a) == 1
s = s.replace(a, a + "#include <cstdlib>\n#include <ctime>\n#include <thread>\n#include <fstream>\n#include <sys/stat.h>\n#include <cerrno>\n", 1)

# --- members and helpers
a = "    double duration_;      ///< Duration of the INIT ramp-up to default pose (3 s).\n"
assert s.count(a) == 1
s = s.replace(a, a + """    // [standing-start patch v3, fail-closed] see the constructor. INIT ramp from the joint angles captured ONCE, full gains
    // from the first tick (stock: from the angle measured at EVERY tick: restoring torque ratio*kp*(default - q), ~0 at the start).
    bool standing_start_ = false;
    bool init_q_captured_ = false;
    std::array<double, G1_NUM_MOTOR> init_q_{};
    std::string ss_gate_;              // SONIC_START_GATE_FILE ("" = no gate)
    double ss_gate_timeout_ = 0.0;     // SONIC_START_GATE_TIMEOUT_S (0 = none)
    static constexpr std::chrono::milliseconds SS_FRESH{50};
    void SsStatus(const std::string& line) {
      if (!ss_gate_.empty()) { std::ofstream f(ss_gate_ + ".status", std::ios::app); f << line << std::endl; }
    }
    [[noreturn]] void SsFail(int code, const std::string& why) {
      std::cout << "[standing-start] ERROR: " << why << " -> exiting (" << code << "), NO command was sent" << std::endl;
      SsStatus((code == 2 ? "config-error: " : "refused: ") + why);
      std::_Exit(code);
    }
    // "" if the newest rt/lowstate is fresh (< SS_FRESH), finite and within 1 rad of default on every joint, else the reason.
    std::string SsPoseProblem(std::array<double, G1_NUM_MOTOR>* q_out, double* worst_err, int* worst_joint) {
      auto lsd = low_state_buffer_.GetDataWithTime();
      if (!lsd.data) return "no rt/lowstate yet";
      auto age = std::chrono::steady_clock::now() - lsd.timestamp;
      if (age >= SS_FRESH)
        return "rt/lowstate is " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(age).count()) + " ms old";
      *worst_err = 0.0;
      *worst_joint = 0;
      for (int i = 0; i < G1_NUM_MOTOR; i++) {
        (*q_out)[i] = lsd.data->motor_state()[i].q();
        double err = std::isfinite((*q_out)[i]) ? std::abs((*q_out)[i] - default_angles[i]) : 1e9;
        if (err > *worst_err) { *worst_err = err; *worst_joint = i; }
      }
      if (*worst_err > 1.0)
        return "joint " + std::to_string(*worst_joint) + " is " + std::to_string(*worst_err) + " rad from default (limit 1.0)";
      return "";
    }
""", 1)

# --- parse and validate at the top of the constructor
a = "      // Initialize ChannelFactory\n"
assert s.count(a) == 1
s = s.replace(a, """      // [standing-start patch v3] parse + validate every SONIC_* variable FIRST; any error exits (2) before anything starts.
      {
        const char* gate = std::getenv("SONIC_START_GATE_FILE");
        const char* ramp = std::getenv("SONIC_STANDING_START_RAMP_S");
        const char* gt = std::getenv("SONIC_START_GATE_TIMEOUT_S");
        if (gate) ss_gate_ = gate;
        std::cout << "[standing-start] config: SONIC_START_GATE_FILE=" << (gate ? gate : "(unset)")
                  << " SONIC_STANDING_START_RAMP_S=" << (ramp ? ramp : "(unset)")
                  << " SONIC_START_GATE_TIMEOUT_S=" << (gt ? gt : "(unset)") << std::endl;
        if (gate && *gate == '\\0') SsFail(2, "SONIC_START_GATE_FILE is empty");
        if (gt) {
          char* e = nullptr;
          ss_gate_timeout_ = std::strtod(gt, &e);
          if (e == gt || *e != '\\0' || !std::isfinite(ss_gate_timeout_) || ss_gate_timeout_ <= 0.0)
            SsFail(2, std::string("invalid SONIC_START_GATE_TIMEOUT_S='") + gt + "'");
        }
        if (ramp) {
          char* e = nullptr;
          double v = std::strtod(ramp, &e);
          if (e == ramp || *e != '\\0' || !std::isfinite(v) || v < 0.5 || v > 3.0)
            SsFail(2, std::string("invalid SONIC_STANDING_START_RAMP_S='") + ramp + "' (need 0.5 .. 3)");
          standing_start_ = true;
          duration_ = v;
        } else if (gate) {
          SsFail(2, "SONIC_START_GATE_FILE is set but SONIC_STANDING_START_RAMP_S is not (the stock ramp folds a standing robot)");
        }
        std::cout << "[standing-start] mode: " << (standing_start_ ? "standing start, INIT ramp " + std::to_string(duration_) + " s" : std::string("stock"))
                  << (gate ? ", gated" : "") << (ss_gate_timeout_ > 0.0 ? ", gate timeout " + std::to_string(ss_gate_timeout_) + " s" : std::string(""))
                  << std::endl;
      }

""" + a, 1)

# --- gate wait with continuous pose check, capture, synchronous first INIT tick
a = "      // create threads\n"
assert s.count(a) == 1
s = s.replace(a, """      // [standing-start patch v3] gate wait (nothing is sent) with a continuous pose check, then capture with no wait.
      if (!ss_gate_.empty()) {
        const char* gate = ss_gate_.c_str();
        struct timespec t0;
        clock_gettime(CLOCK_REALTIME, &t0);
        t0.tv_nsec -= 10000000;  // file mtimes use a coarser clock: accept a touch up to 10 ms "before" t0
        if (t0.tv_nsec < 0) { t0.tv_nsec += 1000000000; t0.tv_sec -= 1; }
        std::cout << "[start-gate] loaded; NO rt/lowcmd until " << gate << " is touched AFTER this line" << std::endl;
        SsStatus("loaded");
        auto gate_start = std::chrono::steady_clock::now();
        auto last_note = gate_start;
        std::string last_pose = "unchecked";
        std::array<double, G1_NUM_MOTOR> q_tmp{};
        double we = 0.0;
        int wj = 0;
        while (true) {
          std::string pose = SsPoseProblem(&q_tmp, &we, &wj);
          if (pose != last_pose && (pose.empty() || last_pose.empty() || last_pose == "unchecked" ||
                                    std::chrono::steady_clock::now() - last_note > std::chrono::seconds(1))) {
            std::cout << "[start-gate] " << (pose.empty() ? "pose-ok" : "pose-bad: " + pose) << std::endl;
            SsStatus(pose.empty() ? "pose-ok" : "pose-bad: " + pose);
            last_pose = pose;
            last_note = std::chrono::steady_clock::now();
          }
          struct stat st;
          struct timespec now;
          errno = 0;
          clock_gettime(CLOCK_REALTIME, &now);
          if (stat(gate, &st) == 0) {
            bool after_t0 = st.st_mtim.tv_sec > t0.tv_sec ||
                            (st.st_mtim.tv_sec == t0.tv_sec && st.st_mtim.tv_nsec >= t0.tv_nsec);
            bool not_future = st.st_mtim.tv_sec < now.tv_sec + 1 ||
                              (st.st_mtim.tv_sec == now.tv_sec + 1 && st.st_mtim.tv_nsec <= now.tv_nsec);
            if (after_t0 && not_future) break;
          }
          int stat_errno = errno;
          auto t = std::chrono::steady_clock::now();
          if (t - last_note > std::chrono::seconds(5)) {
            last_note = t;
            std::cout << "[start-gate] still waiting for " << gate;
            if (stat_errno != ENOENT && stat_errno != 0) std::cout << " (stat: " << std::strerror(stat_errno) << ")";
            std::cout << std::endl;
          }
          if (ss_gate_timeout_ > 0.0 && std::chrono::duration<double>(t - gate_start).count() > ss_gate_timeout_)
            SsFail(2, "gate not opened within SONIC_START_GATE_TIMEOUT_S");
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
      }
      if (standing_start_) {
        double we = 0.0;
        int wj = 0;
        std::string pose = SsPoseProblem(&init_q_, &we, &wj);
        // A stale / missing sample is retried (gated: up to 20 ms in 2 ms steps, the robot is already released; no gate: up to
        // 1 s). A joint more than 1 rad off is never retried.
        const int tries = ss_gate_.empty() ? 50 : 10;
        const auto step = std::chrono::milliseconds(ss_gate_.empty() ? 20 : 2);
        for (int k = 0; k < tries && !pose.empty() && pose.rfind("joint", 0) != 0; k++) {
          std::this_thread::sleep_for(step);
          pose = SsPoseProblem(&init_q_, &we, &wj);
        }
        if (!pose.empty()) SsFail(3, "pose at the start: " + pose);
        init_q_captured_ = true;
        std::cout << "[standing-start] pose captured, largest distance from default " << we << " rad (joint " << wj
                  << "): INIT ramp " << duration_ << " s from these angles" << std::endl;
        InitControl();  // first INIT tick now, so the writer thread has a command the moment it starts
      }
""" + a, 1)

a = "      SetThreadPriority();\n    }\n"
assert s.count(a) == 1
s = s.replace(a, """      SetThreadPriority();
      if (!ss_gate_.empty()) {
        std::cout << "[start-gate] open: control threads started" << std::endl;
        SsStatus("open");
      }
    }
""", 1)

a = """          double current_pos = ls->motor_state()[i].q();
          motor_command_tmp.q_target.at(i) =
              static_cast<float>(current_pos * (1.0 - ratio) + default_angles[i] * ratio);"""
assert s.count(a) == 1
s = s.replace(a, """          double current_pos = (standing_start_ && init_q_captured_) ? init_q_[i] : ls->motor_state()[i].q();
          motor_command_tmp.q_target.at(i) =
              static_cast<float>(current_pos * (1.0 - ratio) + default_angles[i] * ratio);""", 1)
open(p, "w").write(s)
print("applied", p)

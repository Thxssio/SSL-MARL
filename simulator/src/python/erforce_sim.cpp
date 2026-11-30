/***************************************************************************
 *   Python bindings for the ER-Force simulator core (RL / MARL usage)      *
 *                                                                         *
 *   Drives camun::simulator::Simulator synchronously (no Qt event loop,   *
 *   no UDP). All values exposed to python are in the SSL vision frame:    *
 *     x along the field length (goals at +-L/2), y along the width,       *
 *     meters, m/s, radians (counter-clockwise from +x).                   *
 ***************************************************************************/

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "simulator/simulator.h"
#include "core/timer.h"
#include "core/configuration.h"
#include "protobuf/command.h"
#include "protobuf/robot.h"
#include "protobuf/sslsim.h"
#include "protobuf/ssl_sim/ssl_simulation_control.pb.h"

#include <QCoreApplication>
#include <clocale>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>

namespace py = pybind11;
using camun::simulator::Simulator;

namespace {

constexpr qint64 SIM_SUBSTEP_NS = 5'000'000; // 5 ms, same as the realtime simulator
constexpr int ROBOT_COLS = 10;               // see SimCore::robots docstring

struct RobotFeedback {
    bool ballDetected = false;
    bool capCharged = false;
};

class SimCore {
public:
    SimCore(const std::string& geometry, const std::string& realism, int nBlue, int nYellow,
            uint32_t seed, bool vision)
        : m_nBlue(nBlue), m_nYellow(nYellow)
    {
        if (nBlue < 0 || nBlue > 16 || nYellow < 0 || nYellow > 16) {
            throw std::invalid_argument("robots per team must be in [0, 16]");
        }
        std::setlocale(LC_NUMERIC, "C");

        if (!loadConfiguration(QString::fromStdString("simulator/" + geometry), &m_setup, false)) {
            throw std::runtime_error("could not load geometry config 'simulator/" + geometry + "'");
        }
        amun::Command* cmd = new amun::Command;
        Command c{cmd};
        if (!loadConfiguration(QString::fromStdString("simulator-realism/" + realism),
                               cmd->mutable_simulator()->mutable_realism_config(), true)) {
            throw std::runtime_error("could not load realism config 'simulator-realism/" + realism + "'");
        }

        // simulation time is driven manually (scaling 0 = frozen clock)
        m_timer.setTime(1'000'000'000LL, 0.0);
        m_sim = std::make_unique<Simulator>(&m_timer, m_setup, true);
        m_sim->setVisionEnabled(vision);
        m_sim->setScaling(0.0);
        m_sim->seedPRGN(seed);

        QObject::connect(m_sim.get(), &Simulator::sendRadioResponses,
                         [this](const QList<robot::RadioResponse>& responses) {
            for (const auto& r : responses) {
                if (!r.has_is_blue()) continue;
                auto& fb = r.is_blue() ? m_feedbackBlue[r.id()] : m_feedbackYellow[r.id()];
                fb.ballDetected = r.ball_detected();
                fb.capCharged = r.cap_charged();
            }
        });

        robot::Specs specs;
        robotSetDefault(&specs);
        auto* blue = cmd->mutable_set_team_blue();
        auto* yellow = cmd->mutable_set_team_yellow();
        for (int i = 0; i < nBlue; ++i) { auto* r = blue->add_robot(); r->CopyFrom(specs); r->set_id(i); }
        for (int i = 0; i < nYellow; ++i) { auto* r = yellow->add_robot(); r->CopyFrom(specs); r->set_id(i); }
        cmd->mutable_simulator()->set_enable(true);
        cmd->mutable_transceiver()->set_charge(true);
        m_sim->handleCommand(c);

        m_robotRadius = specs.radius();
    }

    // ------------------------------------------------------------- robot dynamics
    // Default ER-Force robot specs (robotSetDefault) as a flat dict of the tunable fields.
    static std::map<std::string, float> defaultSpecs()
    {
        robot::Specs s;
        robotSetDefault(&s);
        const auto& st = s.strategy();
        return {
            {"mass", s.mass()}, {"v_max", s.v_max()}, {"omega_max", s.omega_max()},
            {"shot_linear_max", s.shot_linear_max()}, {"dribbler_width", s.dribbler_width()},
            {"shoot_radius", s.shoot_radius()},
            {"a_speedup_f", st.a_speedup_f_max()}, {"a_speedup_s", st.a_speedup_s_max()},
            {"a_speedup_phi", st.a_speedup_phi_max()}, {"a_brake_f", st.a_brake_f_max()},
            {"a_brake_s", st.a_brake_s_max()}, {"a_brake_phi", st.a_brake_phi_max()},
        };
    }

    // Recreate every robot of one team with the default specs plus `overrides`
    // (keys as in default_specs()). The simulator rebuilds the rigid bodies, so call it
    // before teleporting the robots (e.g. at the start of an episode).
    // Note: without simulation_limits the simulator uses the *strategy* accelerations x2.
    void setTeamSpecs(bool isBlue, const std::map<std::string, float>& overrides)
    {
        robot::Specs specs;
        robotSetDefault(&specs);
        auto* st = specs.mutable_strategy();
        for (const auto& [k, v] : overrides) {
            if (k == "mass") specs.set_mass(v);
            else if (k == "v_max") specs.set_v_max(v);
            else if (k == "omega_max") specs.set_omega_max(v);
            else if (k == "shot_linear_max") specs.set_shot_linear_max(v);
            else if (k == "dribbler_width") specs.set_dribbler_width(v);
            else if (k == "shoot_radius") specs.set_shoot_radius(v);
            else if (k == "a_speedup_f") st->set_a_speedup_f_max(v);
            else if (k == "a_speedup_s") st->set_a_speedup_s_max(v);
            else if (k == "a_speedup_phi") st->set_a_speedup_phi_max(v);
            else if (k == "a_brake_f") st->set_a_brake_f_max(v);
            else if (k == "a_brake_s") st->set_a_brake_s_max(v);
            else if (k == "a_brake_phi") st->set_a_brake_phi_max(v);
            else throw std::invalid_argument("unknown robot spec: " + k);
        }
        const int n = isBlue ? m_nBlue : m_nYellow;
        amun::Command* cmd = new amun::Command;
        Command c{cmd};
        auto* team = isBlue ? cmd->mutable_set_team_blue() : cmd->mutable_set_team_yellow();
        for (int i = 0; i < n; ++i) { auto* r = team->add_robot(); r->CopyFrom(specs); r->set_id(i); }
        m_sim->handleCommand(c);
        (isBlue ? m_feedbackBlue : m_feedbackYellow).clear();
    }

    // ------------------------------------------------------------------ control
    void setCommand(bool isBlue, uint32_t id, float forward, float left, float angular,
                    float kickSpeed, float kickAngle, float dribbler)
    {
        auto& control = isBlue ? m_pendingBlue : m_pendingYellow;
        if (!control) control.reset(new sslsim::RobotControl);
        auto* rc = control->add_robot_commands();
        rc->set_id(id);
        auto* v = rc->mutable_move_command()->mutable_local_velocity();
        v->set_forward(forward);
        v->set_left(left);
        v->set_angular(angular);
        rc->set_kick_speed(kickSpeed);
        rc->set_kick_angle(kickAngle);
        rc->set_dribbler_speed(dribbler);
    }

    // actions: (N, 6) array [forward, left, angular, kick_speed, kick_angle, dribbler_rpm], row i -> robot id i
    void setCommands(bool isBlue, py::array_t<float, py::array::c_style | py::array::forcecast> actions)
    {
        auto a = actions.unchecked<2>();
        if (a.shape(1) != 6) throw std::invalid_argument("actions must have shape (N, 6)");
        for (py::ssize_t i = 0; i < a.shape(0); ++i) {
            setCommand(isBlue, (uint32_t)i, a(i, 0), a(i, 1), a(i, 2), a(i, 3), a(i, 4), a(i, 5));
        }
    }

    void step(double dt)
    {
        if (dt <= 0) throw std::invalid_argument("dt must be positive");
        const qint64 now = m_timer.currentTime();
        // processingStart slightly in the past -> commands are applied in the next tick
        // (plus the configured command delay of the realism config)
        if (m_pendingBlue)   { m_sim->handleRadioCommands(m_pendingBlue, true, now - 1);   m_pendingBlue.reset(); }
        if (m_pendingYellow) { m_sim->handleRadioCommands(m_pendingYellow, false, now - 1); m_pendingYellow.reset(); }

        const qint64 target = now + (qint64)std::llround(dt * 1e9);
        qint64 t = now;
        while (t < target) {
            t = std::min(t + SIM_SUBSTEP_NS, target);
            m_timer.setTime(t, 0.0);
            m_sim->process();
        }
    }

    // ---------------------------------------------------------------- teleports
    void teleportRobot(bool isBlue, uint32_t id, float x, float y, float orientation,
                       float vx, float vy, bool present)
    {
        amun::Command* cmd = new amun::Command;
        Command c{cmd};
        auto* t = cmd->mutable_simulator()->mutable_ssl_control()->add_teleport_robot();
        t->mutable_id()->set_id(id);
        t->mutable_id()->set_team(isBlue ? gameController::Team::BLUE : gameController::Team::YELLOW);
        t->set_x(x * 1000.f);
        t->set_y(y * 1000.f);
        t->set_orientation(orientation);
        t->set_v_x(vx * 1000.f);
        t->set_v_y(vy * 1000.f);
        t->set_v_angular(0.f);
        t->set_present(present);
        m_sim->handleCommand(c);
    }

    void teleportBall(float x, float y, float z, float vx, float vy, float vz)
    {
        amun::Command* cmd = new amun::Command;
        Command c{cmd};
        auto* b = cmd->mutable_simulator()->mutable_ssl_control()->mutable_teleport_ball();
        b->set_x(x * 1000.f);
        b->set_y(y * 1000.f);
        b->set_z(z * 1000.f);
        b->set_vx(vx * 1000.f);
        b->set_vy(vy * 1000.f);
        b->set_vz(vz * 1000.f);
        m_sim->handleCommand(c);
    }

    // ------------------------------------------------------------------- state
    py::array_t<float> robots(bool isBlue) const
    {
        const world::SimulatorState s = m_sim->currentState();
        const auto& list = isBlue ? s.blue_robots() : s.yellow_robots();
        const auto& fbMap = isBlue ? m_feedbackBlue : m_feedbackYellow;
        py::array_t<float> out({(py::ssize_t)list.size(), (py::ssize_t)ROBOT_COLS});
        auto o = out.mutable_unchecked<2>();
        for (int i = 0; i < list.size(); ++i) {
            const auto& r = list.Get(i);
            const auto& q = r.rotation();
            const float yaw = std::atan2(2.f * (q.i() * q.j() + q.k() * q.real()),
                                         1.f - 2.f * (q.j() * q.j() + q.k() * q.k()));
            auto fb = fbMap.find(r.id());
            o(i, 0) = (float)r.id();
            o(i, 1) = r.p_y();          // vision x
            o(i, 2) = -r.p_x();         // vision y
            o(i, 3) = yaw;              // vision orientation
            o(i, 4) = r.v_y();
            o(i, 5) = -r.v_x();
            o(i, 6) = r.r_z();
            o(i, 7) = r.touches_ball() ? 1.f : 0.f;
            o(i, 8) = (fb != fbMap.end() && fb->second.ballDetected) ? 1.f : 0.f;
            o(i, 9) = (fb != fbMap.end() && fb->second.capCharged) ? 1.f : 0.f;
        }
        return out;
    }

    py::array_t<float> ball() const
    {
        const world::SimulatorState s = m_sim->currentState();
        const auto& b = s.ball();
        py::array_t<float> out(6);
        auto o = out.mutable_unchecked<1>();
        o(0) = b.p_y(); o(1) = -b.p_x(); o(2) = b.p_z();
        o(3) = b.v_y(); o(4) = -b.v_x(); o(5) = b.v_z();
        return out;
    }

    double time() const { return (m_timer.currentTime() - 1'000'000'000LL) * 1e-9; }

    py::dict field() const
    {
        const auto& g = m_setup.geometry();
        py::dict d;
        d["length"] = g.field_height();      // along vision x
        d["width"] = g.field_width();        // along vision y
        d["goal_width"] = g.goal_width();
        d["goal_depth"] = g.goal_depth();
        d["boundary_width"] = g.boundary_width();
        d["defense_width"] = g.has_defense_width() ? g.defense_width() : g.defense_stretch();
        d["defense_depth"] = g.has_defense_height() ? g.defense_height() : g.defense_radius();
        d["center_circle_radius"] = g.center_circle_radius();
        d["robot_radius"] = m_robotRadius;
        d["ball_radius"] = 0.0215f;
        return d;
    }

    void seed(uint32_t s) { m_sim->seedPRGN(s); }
    int nBlue() const { return m_nBlue; }
    int nYellow() const { return m_nYellow; }

private:
    Timer m_timer;
    amun::SimulatorSetup m_setup;
    std::unique_ptr<Simulator> m_sim;
    SSLSimRobotControl m_pendingBlue;
    SSLSimRobotControl m_pendingYellow;
    std::map<uint32_t, RobotFeedback> m_feedbackBlue;
    std::map<uint32_t, RobotFeedback> m_feedbackYellow;
    int m_nBlue;
    int m_nYellow;
    float m_robotRadius = 0.09f;
};

} // namespace

// Qt's `slots` keyword macro clashes with pybind11's module definition
#undef slots

PYBIND11_MODULE(erforce_sim, m)
{
    m.doc() = "ER-Force SSL simulator core, stepped synchronously (vision frame, SI units)";

    py::class_<SimCore>(m, "SimCore")
        .def(py::init<const std::string&, const std::string&, int, int, uint32_t, bool>(),
             py::arg("geometry") = "2023B", py::arg("realism") = "None",
             py::arg("n_blue") = 6, py::arg("n_yellow") = 6,
             py::arg("seed") = 0, py::arg("vision") = false)
        .def("set_command", &SimCore::setCommand,
             py::arg("is_blue"), py::arg("id"), py::arg("forward"), py::arg("left"), py::arg("angular"),
             py::arg("kick_speed") = 0.f, py::arg("kick_angle") = 0.f, py::arg("dribbler") = 0.f,
             "Queue a local-velocity command for one robot (applied on the next step).")
        .def("set_commands", &SimCore::setCommands, py::arg("is_blue"), py::arg("actions"),
             "actions: (N,6) [forward, left, angular, kick_speed, kick_angle_deg, dribbler_rpm], row i = robot id i")
        .def("step", &SimCore::step, py::arg("dt"), py::call_guard<py::gil_scoped_release>(),
             "Advance the simulation by dt seconds (internally in 5 ms substeps).")
        .def("teleport_robot", &SimCore::teleportRobot,
             py::arg("is_blue"), py::arg("id"), py::arg("x"), py::arg("y"), py::arg("orientation"),
             py::arg("vx") = 0.f, py::arg("vy") = 0.f, py::arg("present") = true,
             "Teleport is applied during the next simulation tick.")
        .def("teleport_ball", &SimCore::teleportBall,
             py::arg("x"), py::arg("y"), py::arg("z") = 0.f,
             py::arg("vx") = 0.f, py::arg("vy") = 0.f, py::arg("vz") = 0.f)
        .def("robots", &SimCore::robots, py::arg("is_blue"),
             "(N,10) float32: [id, x, y, theta, vx, vy, omega, touches_ball, ball_detected(IR), cap_charged]")
        .def("ball", &SimCore::ball, "(6,) float32: [x, y, z, vx, vy, vz]")
        .def("set_team_specs", &SimCore::setTeamSpecs, py::arg("is_blue"), py::arg("overrides"),
             "Recreate all robots of a team with default specs + overrides (dict, see default_specs). "
             "Robots are rebuilt: teleport them afterwards.")
        .def_static("default_specs", &SimCore::defaultSpecs,
                    "Tunable robot specs of the default ER-Force robot (mass, accelerations, kick, dribbler).")
        .def("field", &SimCore::field)
        .def("seed", &SimCore::seed)
        .def_property_readonly("time", &SimCore::time)
        .def_property_readonly("n_blue", &SimCore::nBlue)
        .def_property_readonly("n_yellow", &SimCore::nYellow);
}

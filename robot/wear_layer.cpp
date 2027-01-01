// The wear layer for a robot's own control loop: the same sums as Motors in layer.py and explained and trusted in stop.py.
// One joint at a time, no memory allocated, nothing to link. Tested against the Python code by tests/test_wear_layer.py.
//
//     g++ -O2 -std=c++17 -shared -fPIC robot/wear_layer.cpp -o wear_layer.so

#ifdef __FAST_MATH__
#error "-ffast-math removes the checks for values that are not numbers"
#endif

#include <algorithm>
#include <cmath>

namespace {
constexpr double FEED = 0.7, SLOW = 0.2, WEAKEST = 0.3, MOVING = 0.3, DOUBT = 0.7, TRUST = 0.9;  // as in ageing.py and stop.py
}

extern "C" {

// Every control step: the torque to ask of a worn joint so that it gives what the controller asked for. If the correction is not a number,
// what the controller asked for. asked must be finite and limit above 0.
// asked, friction, limit: N m (friction: the reading times the joint's usual torque). speed: rad/s. loss: the share of its strength that is gone. trust: 0 to 1, from wear_trust.
double wear_torque(double asked, double speed, double loss, double friction, double trust, double limit) {
    const double added = FEED * std::max(trust * friction, 0.0);
    const double keeps = std::clamp(1 - std::max(trust * loss, 0.0), WEAKEST, 1.0);
    const double moving = std::tanh(speed / SLOW);  // helped the way it moves or, if it is still, the way its motor pulls
    const double way = moving + (1 - std::abs(moving)) * std::tanh(asked / std::max(added, 1e-9));
    const double torque = (asked + added * way) / keeps;
    return std::clamp(std::isfinite(torque) ? torque : asked, -limit, limit);
}

// After every reading: how far to trust it, from n samples of one joint. Torques in shares of the joint's usual torque.
// missing, asked, way, usable: as layer.told gives them. new_*: the joint's reading when new. loss, friction: its wear since then.
// WARNING: a joint that never moved gives no samples to judge by, and its reading is trusted whole, as in the test.
// Samples that are not numbers give no trust.
double wear_trust(int n, const double* missing, const double* asked, const double* way, const unsigned char* usable, double new_loss, double new_friction,
                  double new_offset, double loss, double friction) {
    loss = std::clamp(loss, 0.0, 1 - WEAKEST);
    friction = std::max(friction, 0.0);
    double felt = 0, left = 0;
    for (int i = 0; i < n; ++i) {
        if (!usable[i] || std::abs(way[i]) < MOVING) continue;
        const double change = missing[i] + new_loss * asked[i] + new_friction * way[i] - new_offset;
        const double rest = change + loss * asked[i] + friction * way[i];
        felt += change * change;
        left += rest * rest;
    }
    const double share = 1 - left / std::max(felt, 1e-9);
    return std::isfinite(share) ? std::clamp((share - DOUBT) / (TRUST - DOUBT), 0.0, 1.0) : 0.0;
}
}

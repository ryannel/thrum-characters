// Loss and gradient for measured rays and their incident triangles.
// All buffers are private to the checked Python wrapper in joint.py.
#include <algorithm>
#include <cmath>

namespace {
struct Term { double value, derivative; };

inline Term inside(double x) {
    // Smooth transition near the measurement tolerance. Only the actual
    // exported surface is graded with a hard cutoff.
    double s = 1. / std::sqrt(1. + x*x);
    return {.5*(1. - x*s), -.5*s*s*s};
}

inline Term range(double mm, double width) {
    Term a = inside((mm*mm - 1.) / (2.*width));
    return {a.value, a.derivative*mm/width};
}
}

// Per ray: first and repeated range residuals in mm, normalised image
// coordinates and the perspective scale 1-z/D at the current vertex.
// Per corner: coefficients of (n' . m), |n'|^2, inverse degree and field.
// See joint.corners for the normal n' after a local change of slope.
extern "C" double joint_loss(
    int count, const int *start, const float *corners, const double *data,
    const double *height, const double *dx, const double *dy, const double *opts,
    double *dh, double *gx, double *gy
) {
    const double width = opts[0], band = opts[1], k = opts[2], rigidity = opts[3];
    const double body = opts[4], local = opts[5], first = opts[6], repeat = opts[7];
    constexpr double target = .9961946980917455; // cos(5 degrees)
    double loss = 0.;
    for (int i=0; i<count; ++i) {
        const double *row = data + 5*i;
        const double h = height[i], x = dx[i], y = dy[i];
        const double change = row[4] * (k ? -std::expm1(-k*h)/k : h);
        const double rate = row[4] - k*change;
        Term a = range(change - row[0], width);
        Term b = range(change - row[1], width);
        // Prefer a common interval. A disagreement over 2 mm still has
        // marginal votes and remains impossible in the reported joint score.
        double reward = a.value*b.value + first*a.value + repeat*b.value;
        double grad = a.derivative*(b.value+first) + b.derivative*(a.value+repeat);
        const double tilt = row[2]*x + row[3]*y;
        double u = 0., v = 0.;
        for (int j=start[i]; j<start[i+1]; ++j) {
            const float *c = corners + 8*j;
            const double dot = c[0] + c[1]*x + c[2]*y;
            const double square = 1. + 2.*(c[3]*x+c[4]*y) + c[5]*(x*x+y*y+tilt*tilt);
            const double inv = 1./std::sqrt(std::max(square, 1.e-12));
            const double cosine = dot*inv;
            Term p = inside((target-cosine)/band);
            // A close prediction may disagree with the full frame. Resist
            // increasing an existing error, including errors beyond 5 deg.
            const double weight = c[6]*(c[7] ? local : body);
            const double harm = std::max(0., c[0]-cosine);
            const double hold = (opts[8]+opts[9]*c[7])*harm/(2.*(1.-c[0])+.0008);
            const double fine = opts[10]/(1.+(1.-cosine)/.012);
            reward += weight*(p.value - .5*harm*hold + fine);
            const double d = weight*(-p.derivative/band + hold + fine/(1.012-cosine))*inv;
            u += d*(c[1] - cosine*inv*(c[3]+c[5]*(x+tilt*row[2])));
            v += d*(c[2] - cosine*inv*(c[4]+c[5]*(y+tilt*row[3])));
        }
        loss += .5*(opts[11]*h*h + rigidity*(x*x+y*y)) - reward;
        dh[i] = opts[11]*h - grad*rate;
        gx[i] = rigidity*x - u;
        gy[i] = rigidity*y - v;
    }
    return loss;
}

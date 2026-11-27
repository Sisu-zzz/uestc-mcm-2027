// Coherent response of a calibration trihedral after unfolding three reflections.
#include <cmath>
#include <complex>
extern "C" void scan_trihedral(int n, int midpoints, int nfft,
    const double* points, const double* centers, const std::complex<float>* echo,
    double f0, double df, double light, double* out) {
    const double cycle = 2 * std::acos(-1.0);
    for (int p = 0; p < n; ++p) {
        std::complex<double> sums[2] = {};
        for (int i = 0; i < midpoints; ++i) {
            double d2 = 0;
            for (int axis = 0; axis < 3; ++axis) {
                const double diff = points[3*p+axis] - centers[3*i+axis];
                d2 += diff*diff;
            }
            const double delay = 2*std::sqrt(d2)/light;
            const double index = delay*df*nfft;
            const int k = int(index);
            if (k < 0 || k+1 >= nfft) continue;
            const float frac = float(index-k);
            const auto phasor = std::polar(1.,cycle*f0*delay);
            for (int half = 0; half < 2; ++half) {
                const auto* s = echo + (2*i+half)*nfft + k;
                sums[half] += phasor * std::complex<double>(s[0]+frac*(s[1]-s[0]));
            }
        }
        out[3*p] = std::abs(sums[0]+sums[1]);
        out[3*p+1] = std::abs(sums[0]);
        out[3*p+2] = std::abs(sums[1]);
    }
}

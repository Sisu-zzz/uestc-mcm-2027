// Linear time interpolation and its transpose for the common-offset geological profile.
extern "C" void forward(int pixels, int samples, int traces, const int* selected,
                        const int* left, const float* a, const float* b,
                        const double* model, double* output) {
    for (int row = 0; row < traces; ++row) {
        int offset = selected[row]*pixels;
        double* trace = output+row*samples;
        for (int j = 0; j < pixels; ++j) {
            int index = offset+j;
            int k = left[index];
            trace[k] += a[index]*model[j];
            trace[k+1] += b[index]*model[j];
        }
    }
}
extern "C" void adjoint(int pixels, int samples, int traces, const int* selected,
                        const int* left, const float* a, const float* b,
                        const double* data, double* output) {
    for (int row = 0; row < traces; ++row) {
        int offset = selected[row]*pixels;
        const double* trace = data+row*samples;
        for (int j = 0; j < pixels; ++j) {
            int index = offset+j;
            int k = left[index];
            output[j] += a[index]*trace[k]+b[index]*trace[k+1];
        }
    }
}

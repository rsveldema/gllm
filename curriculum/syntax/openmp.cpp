void increment_elements(int count, int* values) {
    #pragma omp parallel for
    for (int i = 0; i < count; i++) {
        values[i]++;
    }
}

void increment_histogram_bins(int count, int* bins) {
    #pragma omp parallel for
    for (int bin = 0; bin < count; bin++) {
        bins[bin]++;
    }
}

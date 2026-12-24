// Scalar code for one neuron of a space-time box. S, J, index tables and
// the partition sum are generated in gpu.py for the input dimension.
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__ void
#define INDEX int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return
struct Jet {
    float v, a[S], b;
    FN float D() const {
        float d = b;
        #pragma unroll
        for (int j=0; j<S; ++j) d += fabsf(a[j]);
        return d;
    }
};
FN Jet operator+(Jet x, Jet y) {
    x.v += y.v; x.b += y.b;
    #pragma unroll
    for (int j=0; j<S; ++j) x.a[j] += y.a[j];
    return x;
}
FN Jet operator*(Jet x, float c) {
    x.v *= c; x.b *= fabsf(c);
    #pragma unroll
    for (int j=0; j<S; ++j) x.a[j] *= c;
    return x;
}
FN Jet operator*(Jet x, Jet y) {
    Jet t;
    t.v = x.v*y.v;
    t.b = fabsf(x.v)*y.b + fabsf(y.v)*x.b + x.D()*y.D();
    #pragma unroll
    for (int j=0; j<S; ++j) t.a[j] = x.v*y.a[j]+y.v*x.a[j];
    return t;
}
// Channel-major layout: centres, signed slopes, then unsigned radii.
FN Jet readjet(const float *p, int stride) {
    Jet x;
    x.v = p[0]; x.b = p[(S+1)*stride];
    #pragma unroll
    for (int j=0; j<S; ++j) x.a[j] = p[(1+j)*stride];
    return x;
}
FN void store(float *p, int stride, Jet x) {
    p[0] = x.v; p[(S+1)*stride] = x.b;
    #pragma unroll
    for (int j=0; j<S; ++j) p[(1+j)*stride] = x.a[j];
}
FN float p4(float x) { return x*(1.f-x*x)*(16.f-24.f*x*x); }
FN float secant(float u, float t, float d) {
    if (d == 0.f) return 0.f;
    float w = tanhf(u+d);
    if (d > .125f) return (p4(w)-p4(t))/d;
    // Divided difference of 16t - 40t^3 + 24t^5 times the divided
    // difference of tanh. Avoid subtracting two nearly equal values.
    float a = tanhf(d), h = (1.f-t*t)*(a/d)/(1.f+t*a);
    float c = t*t+t*w+w*w;
    return h*(16.f - 40.f*c + 24.f*(t*t*c + w*w*w*(t+w)));
}
KERNEL activate(int n, int width, int first, const float *pre, const float *W,
                const float *eps, float *out) {
    INDEX;
    Jet x = {};
    if (first) {
        x.v = pre[i];
        #pragma unroll
        for (int j=0; j<S; ++j) x.a[j] = eps[(i/width)*S+j]*W[(i%width)*S+j];
    } else x = readjet(pre+i, J*n);
    const float d = x.D(), t = tanhf(x.v), z = t*t, l = 1.f-z;
    const float p[] = {t, l, -2.f*t*l, l*(6.f*z-2.f), p4(t),
        l*(16.f+z*(-120.f+120.f*z)), t*l*(-272.f+z*(960.f-720.f*z))};
    const float M[] = {.77f, 2.f, 4.1f, 16.f, 82.f, 272.f};
    #pragma unroll
    for (int k=0; k<=4; ++k) {
        float sigma = k==4 ? secant(x.v,t,d) : p[k+1];
        float m = fminf(M[k], fabsf(p[k+2])+M[k+1]*d);
        Jet g = x*sigma;
        g.v = p[k]; g.b += (k==4 ? 1.f : .5f)*m*d*d;
        store(out+k*n+i, 5*n, g);
    }
}
KERNEL seed(int n, int width, const float *g, const float *W, float *out) {
    INDEX;
    int j=blockIdx.y, k=order[j];
    Jet u=readjet(g+k*n+i, 5*n);
    for (int l=0; l<k; ++l) u=u*W[(i%width)*S+axis[j][l]];
    store(out+j*n+i, J*n, u);
}
KERNEL chain(int n, const float *g, const float *pre, float *out) {
    INDEX;
    int j = blockIdx.y;
    #define G(k) readjet(g+(k)*n+i, 5*n)
    #define X(mask) readjet(pre+subset[j][mask]*n+i, J*n)
    Jet t;
    switch (order[j]) {
        REPLACE_PARTITIONS
    }
    store(out+j*n+i, J*n, t);
    #undef G
    #undef X
}
KERNEL mask(int n, int j, const float *y, const float *eps, const float *in, float *out) {
    INDEX;
    int k = blockIdx.y, c = cut[j][k][0];
    float x = y[i*S+j], e = eps[i*S+j];
    Jet b = {}, db = {};
    b.v = x*(1.f-x); db.v = 1.f-2.f*x;
    b.a[j] = e*db.v; db.a[j] = -2.f*e; b.b = e*e;
    Jet t = b*readjet(in+k*n+i, J*n);
    if (c>0) t=t+(db*readjet(in+cut[j][k][1]*n+i, J*n))*float(c);
    if (c>1) t=t+readjet(in+cut[j][k][2]*n+i, J*n)*float(-c*(c-1));
    store(out+k*n+i, J*n, t);
}
KERNEL curvature(int n, int heat, const float *in, float *out) {
    INDEX;
    int j=blockIdx.y;
    Jet t = readjet(in+op[j][S-1+heat]*n+i, J*n);
    #pragma unroll
    for (int k=0; k<S-1; ++k)
        t=t+readjet(in+op[j][k]*n+i, J*n)*(heat ? -.1f : -1.f);
    store(out+j*n+i, S*n, t);
}
// Gauss nodes: propagate g, grad g and the signed raw operator Lg.
// L tanh(g) = tanh'(g) Lg + tanh''(g) (1_wave g_t² - lambda |grad_x g|²).
KERNEL point(int n, int width, int heat, int first, const float *pre,
             const float *W, float *out) {
    INDEX;
    float t = tanhf(pre[i]), l = 1.f-t*t, space=0.f, time=0.f;
    out[i]=t;
    #pragma unroll
    for (int j=0; j<S; ++j) {
        float v = first ? W[(i%width)*S+j] : pre[(1+j)*n+i];
        if (j==S-1) time=v; else space+=v*v;
        out[(1+j)*n+i] = v*l;
    }
    float op0 = first ? (heat ? time : 0.f) : pre[(1+S)*n+i];
    float q = heat ? -.1f*space : time*time-space;
    out[(1+S)*n+i] = l*(op0-2.f*t*q);
}
KERNEL residual(int n, int heat, const float *x, const float *in, float *r) {
    INDEX;
    float v = in[i], u = in[(S+1)*n+i], B=1.f;
    #pragma unroll
    for (int j=0; j<S-1; ++j) {
        float y=x[S*i+j], b=y*(1.f-y);
        u=b*u-(heat ? .2f : 2.f)*B*((1.f-2.f*y)*in[(j+1)*n+i]-v);
        B*=b;
    }
    r[i]=u;
}

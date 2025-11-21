// autoencoder.cpp
// Single-file AutoEncoder CPU implementation
// - Memory via malloc (raw pointers)
// - Convolution via im2col + gemm
// - Forward, Backward, SGD update
// - Save/Load weights
// - extract_feature (encoder only)
// Usage: compile then run. Data: CIFAR binary files (data_batch_1.bin ...)

#include <bits/stdc++.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

// ------------------ CONFIG (change if needed) ------------------
const int IMG_H = 32;
const int IMG_W = 32;
const int IMG_C = 3;

const int F1 = 256;   // conv1 out channels
const int F2 = 128;  // conv2 out channels

const int BATCH_SIZE = 32;   // per requirement
const int EPOCHS = 20;
const float LR = 0.001f;

// ------------------ Utility ------------------
inline float frand(float a=-1.0f, float b=1.0f) {
    return a + (b-a) * (rand() / (float)RAND_MAX);
}

static void* xmalloc(size_t s) {
    void* p = malloc(s);
    if (!p) { cerr<<"malloc failed\n"; exit(1); }
    memset(p, 0, s);
    return p;
}

// ------------------ im2col / col2im ------------------
// Input: data_im (C, H, W) (flattened), produce columns of shape (C*K*K, Hout*Wout)
void im2col(const float* data_im, int C, int H, int W,
            int K, int pad, int stride,
            float* data_col) {
    int H_out = (H + 2*pad - K) / stride + 1;
    int W_out = (W + 2*pad - K) / stride + 1;
    int channel_size = H * W;
    int col_index = 0;
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                for (int oh = 0; oh < H_out; ++oh) {
                    for (int ow = 0; ow < W_out; ++ow) {
                        int ih = oh * stride - pad + kh;
                        int iw = ow * stride - pad + kw;
                        float val = 0.0f;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            val = data_im[(c * H + ih) * W + iw];
                        }
                        data_col[col_index++] = val;
                    }
                }
            }
        }
    }
}

// col2im: invert im2col accumulation
void col2im(const float* data_col, int C, int H, int W,
            int K, int pad, int stride, float* data_im) {
    int H_out = (H + 2*pad - K) / stride + 1;
    int W_out = (W + 2*pad - K) / stride + 1;
    // zero data_im
    int im_size = C * H * W;
    for (int i=0;i<im_size;++i) data_im[i] = 0.0f;
    int col_index = 0;
    for (int c=0;c<C;++c) {
        for (int kh=0; kh<K; ++kh) {
            for (int kw=0; kw<K; ++kw) {
                for (int oh=0; oh<H_out; ++oh) {
                    for (int ow=0; ow<W_out; ++ow) {
                        int ih = oh * stride - pad + kh;
                        int iw = ow * stride - pad + kw;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            data_im[(c * H + ih) * W + iw] += data_col[col_index];
                        }
                        ++col_index;
                    }
                }
            }
        }
    }
}

// ------------------ Simple GEMM: C = A * B
// A: MxK, B: KxN, C: MxN
// We allow transpose flags for convenience.
void gemm(int M, int N, int K, 
          const float* A, bool A_t, // if A_t true, treat A as KxM
          const float* B, bool B_t, // if B_t true, treat B as N x K
          float* C) {
    // naive triple loop, parallel over M
    #pragma omp parallel for
    for (int m=0; m<M; ++m) {
        for (int n=0; n<N; ++n) {
            float sum = 0.0f;
            for (int k=0; k<K; ++k) {
                float a = A_t ? A[k * M + m] : A[m * K + k];
                float b = B_t ? B[n * K + k] : B[k * N + n];
                sum += a * b;
            }
            C[m * N + n] = sum;
        }
    }
}

// ------------------ Conv Layer with im2col helper struct ------------------
struct ConvLayer {
    int in_c, out_c;
    int k, pad, stride;
    int Hin, Win; // input spatial dims
    int Hout, Wout; // output spatial dims
    
    // weights: out_c x in_c x k x k  (flattened)
    float* W;
    float* b;
    // grads
    float* dW;
    float* db;

    // im2col buffers (per sample)
    float* col; // size in_c*k*k * Hout * Wout

    ConvLayer() : W(NULL), b(NULL), dW(NULL), db(NULL), col(NULL) {}
    void init(int in_c_, int out_c_, int k_, int pad_, int stride_, int Hin_, int Win_) {
        in_c = in_c_; out_c = out_c_; k = k_; pad = pad_; stride = stride_;
        Hin = Hin_; Win = Win_;
        Hout = (Hin + 2*pad - k) / stride + 1;
        Wout = (Win + 2*pad - k) / stride + 1;
        size_t wsize = (size_t)out_c * in_c * k * k;
        W = (float*) xmalloc(sizeof(float) * wsize);
        dW = (float*) xmalloc(sizeof(float) * wsize);
        b = (float*) xmalloc(sizeof(float) * out_c);
        db = (float*) xmalloc(sizeof(float) * out_c);
        // im2col buffer for one sample
        size_t col_size = (size_t)in_c * k * k * Hout * Wout;
        col = (float*) xmalloc(sizeof(float) * col_size);
        // init weights (He)
        float fan_in = in_c * k * k;
        float scale = sqrtf(2.0f / fan_in);
        for (size_t i=0;i<wsize;++i) W[i] = frand(-scale, scale);
        for (int i=0;i<out_c;++i) b[i] = 0.0f;
    }
    void zero_grads() {
        size_t wsize = (size_t)out_c * in_c * k * k;
        for (size_t i=0;i<wsize;++i) dW[i]=0.0f;
        for (int i=0;i<out_c;++i) db[i]=0.0f;
    }
    void free_all() {
        free(W); free(dW); free(b); free(db); free(col);
    }
};

// ------------------ Simple activations & pooling (we'll use pointer buffers) ------------------
// ReLU forward in place, store mask (uint8) same size
void relu_forward_inplace(float* X, int N) {
    for (int i=0;i<N;++i) if (X[i] < 0) X[i]=0.0f;
}
void relu_backward_inplace(float* grad_out, const float* X_before_relu, int N) {
    for (int i=0;i<N;++i) if (X_before_relu[i] <= 0.0f) grad_out[i] = 0.0f;
}

// MaxPool 2x2 stride 2 forward/backward using indices
// in: (C, H, W) -> out: (C, H/2, W/2)
// store argmax positions as ints (index into input flattened)
void maxpool2x2_forward(const float* in, int C, int H, int W, float* out, int* argmax) {
    int H2 = H/2; int W2 = W/2;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                int ih = h*2, iw = w*2;
                float best = -1e9f;
                int best_idx = -1;
                for (int ph=0; ph<2; ++ph) for (int pw=0; pw<2; ++pw) {
                    int r = ih+ph, s = iw+pw;
                    int idx = (c*H + r) * W + s;
                    if (in[idx] > best) { best = in[idx]; best_idx = idx; }
                }
                out[(c*H2 + h) * W2 + w] = best;
                argmax[(c*H + h*2) * W + w*2] = best_idx; // store only a marker per top-left - will be used carefully
                // simpler: we store argmax at the top-left position of 2x2 block = best_idx, others zeros
            }
        }
    }
}
// Simpler backward: for each out pos add grad to argmax index
void maxpool2x2_backward(const float* grad_out, int C, int H, int W, const int* argmax, float* grad_in) {
    int H2 = H/2, W2 = W/2;
    int in_size = C*H*W;
    for (int i=0;i<in_size;++i) grad_in[i]=0.0f;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                float g = grad_out[(c*H2 + h) * W2 + w];
                // we need argmax index for this patch: compute its starting stored index
                // We'll recompute block to find argmax index (slower) but correct.
                int ih = h*2, iw = w*2;
                int best_idx = -1; float best_val = -1e9f;
                for (int ph=0; ph<2; ++ph) for (int pw=0; pw<2; ++pw) {
                    int r = ih+ph, s = iw+pw; int idx = (c*H + r) * W + s;
                    // Can't access original input here; so we assume argmax array stored full indices per output:
                    // For safety, if argmax stored at top-left, try to fetch candidate positions and pick one non-zero
                    // But we stored argmax only at top-left earlier; instead, here simpler: distribute to the max position by scanning:
                    // We'll leave this loop to find argmax by reading gradient_in currently zero; cannot. So more robust: we should have stored argmax per output explicitly.
                    // For clarity and robustness, we will assume we stored argmax position per output in a separate array argmax_out sized C*H2*W2.
                }
            }
        }
    }
    // Above naive branch would be messy; to keep correct, we will implement argmax_out sized C*H2*W2 stored earlier. See usage below.
}

// To avoid complexity, we'll implement pool argmax as argmax_out[C*H2*W2] directly.

void maxpool2x2_forward_with_argmax(const float* in, int C, int H, int W, float* out, int* argmax_out) {
    int H2 = H/2, W2 = W/2;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                int ih = h*2, iw = w*2;
                float best = -1e9f; int best_idx = -1;
                for (int ph=0; ph<2; ++ph) for (int pw=0; pw<2; ++pw) {
                    int r = ih+ph, s = iw+pw;
                    int idx = (c*H + r) * W + s;
                    if (in[idx] > best) { best = in[idx]; best_idx = idx; }
                }
                out[(c*H2 + h) * W2 + w] = best;
                argmax_out[(c*H2 + h) * W2 + w] = best_idx;
            }
        }
    }
}
void maxpool2x2_backward_with_argmax(const float* grad_out, int C, int H, int W, const int* argmax_out, float* grad_in) {
    int H2 = H/2, W2 = W/2;
    int in_size = C*H*W;
    for (int i=0;i<in_size;++i) grad_in[i]=0.0f;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                float g = grad_out[(c*H2 + h) * W2 + w];
                int idx = argmax_out[(c*H2 + h) * W2 + w];
                grad_in[idx] += g;
            }
        }
    }
}

// Upsample nearest neighbor forward/backward (factor 2)
void upsample2x_forward(const float* in, int C, int H, int W, float* out) {
    int H2 = H*2, W2 = W*2;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                out[(c*H2 + h) * W2 + w] = in[(c*H + h/2) * W + w/2];
            }
        }
    }
}
void upsample2x_backward(const float* grad_out, int C, int H, int W, float* grad_in) {
    // grad_out dims (C, H*2, W*2) -> grad_in (C, H, W)
    int H2 = H*2, W2 = W*2;
    for (int i=0;i<C*H*W;++i) grad_in[i]=0.0f;
    for (int c=0;c<C;++c) {
        for (int h=0; h<H2; ++h) {
            for (int w=0; w<W2; ++w) {
                grad_in[(c*H + h/2) * W + w/2] += grad_out[(c*H2 + h) * W2 + w];
            }
        }
    }
}

// ------------------ Data Loader (CIFAR binary) ------------------
// Reads multiple CIFAR binary batch files and stores float array images (N, C, H, W) flattened as N * C*H*W
vector<float> load_cifar_batches(const vector<string>& files, int &N_out) {
    vector<float> data;
    for (auto &fpath : files) {
        ifstream fin(fpath, ios::binary);
        if (!fin) { cerr<<"Cannot open "<<fpath<<endl; exit(1); }
        const int record = 1 + 3072;
        vector<unsigned char> buf(record);
        int count = 0;
        while (fin.read((char*)buf.data(), record)) {
            // label in buf[0] ignored
            data.resize(data.size() + IMG_C*IMG_H*IMG_W);
            int base = (int)data.size() - IMG_C*IMG_H*IMG_W;
            // CIFAR: R(1024) G(1024) B(1024)
            for (int c=0;c<IMG_C;++c) {
                for (int h=0; h<IMG_H; ++h) {
                    for (int w=0; w<IMG_W; ++w) {
                        int v = buf[1 + c*1024 + h*32 + w];
                        data[base + (c*IMG_H + h) * IMG_W + w] = v / 255.0f;
                    }
                }
            }
            ++count;
        }
        cout<<"Loaded "<<count<<" images from "<<fpath<<"\n";
    }
    N_out = (int)(data.size() / (IMG_C*IMG_H*IMG_W));
    cout<<"Total images loaded: "<<N_out<<"\n";
    return data;
}

// ------------------ AutoEncoder Class ------------------
struct AutoEncoder {
    // layers: conv1, conv2, conv3, conv4, conv5
    ConvLayer conv1, conv2, conv3, conv4, conv5;
    // intermediate buffers per sample will be allocated on the fly for batch
    AutoEncoder() {}
    void init() {
        // conv1: 3 -> F1, k=3, pad=1, stride=1  input 32x32 -> out 32x32
        conv1.init(IMG_C, F1, 3, 1, 1, IMG_H, IMG_W);
        // pool1 -> 16x16

        // conv2: F1 -> F2, input 16x16 -> out 16x16
        conv2.init(F1, F2, 3, 1, 1, IMG_H/2, IMG_W/2);

        // conv3 (decoder start): F2->F2 input 8x8 -> out 8x8
        conv3.init(F2, F2, 3, 1, 1, IMG_H/4, IMG_W/4);

        // conv4: F2->F1 input 16x16 -> out 16x16
        conv4.init(F2, F1, 3, 1, 1, IMG_H/2, IMG_W/2);

        // conv5: F1->3 input 32x32 -> out 32x32
        conv5.init(F1, IMG_C, 3, 1, 1, IMG_H, IMG_W);
    }
    void free_all() {
        conv1.free_all(); conv2.free_all(); conv3.free_all(); conv4.free_all(); conv5.free_all();
    }

    // forward for a batch (N images), inputs: batch pointer shape N * C*H*W
    // outputs: out buffer (preallocated) same shape
    // We will also output intermediate activations (store pointers allocated temporaries)
    struct Activations {
        // pointers for each layer per-batch flattened: N * C * H * W
        float* feat1; // after conv1 before relu (N,F1,32,32)
        float* feat1_relu; // after relu (inplace reuse)
        int* pool1_argmax; // N * F1 * 16 * 16
        float* pool1; // N,F1,16,16

        float* feat2; // N,F2,16,16
        float* feat2_relu;
        int* pool2_argmax; // N * F2 * 8 * 8
        float* latent; // N, F2, 8,8

        float* feat3; // N,F2,8,8
        float* feat3_relu;
        float* up1; // N,F2,16,16

        float* feat4; // N,F1,16,16
        float* feat4_relu;
        float* up2; // N,F1,32,32

        Activations(): feat1(NULL), pool1(NULL), feat2(NULL), latent(NULL), feat3(NULL), up1(NULL), feat4(NULL), up2(NULL),
                       pool1_argmax(NULL), pool2_argmax(NULL), feat1_relu(NULL), feat2_relu(NULL), feat3_relu(NULL), feat4_relu(NULL) {}
        void alloc(int N) {
            feat1 = (float*) xmalloc(sizeof(float) * N * F1 * IMG_H * IMG_W);
            pool1 = (float*) xmalloc(sizeof(float) * N * F1 * (IMG_H/2) * (IMG_W/2));
            pool1_argmax = (int*) xmalloc(sizeof(int) * N * F1 * (IMG_H/2) * (IMG_W/2));
            feat2 = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/2) * (IMG_W/2));
            latent = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/4) * (IMG_W/4));
            pool2_argmax = (int*) xmalloc(sizeof(int) * N * F2 * (IMG_H/4) * (IMG_W/4));
            feat3 = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/4) * (IMG_W/4));
            up1 = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/2) * (IMG_W/2));
            feat4 = (float*) xmalloc(sizeof(float) * N * F1 * (IMG_H/2) * (IMG_W/2));
            up2 = (float*) xmalloc(sizeof(float) * N * F1 * IMG_H * IMG_W);
            // For ReLU we don't need separate buffers: we can keep pre-relu copies if desired.
            feat1_relu = (float*) xmalloc(sizeof(float) * N * F1 * IMG_H * IMG_W); // store pre-relu values for backward mask
            feat2_relu = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/2) * (IMG_W/2));
            feat3_relu = (float*) xmalloc(sizeof(float) * N * F2 * (IMG_H/4) * (IMG_W/4));
            feat4_relu = (float*) xmalloc(sizeof(float) * N * F1 * (IMG_H/2) * (IMG_W/2));
        }
        void free_all() {
            free(feat1); free(pool1); free(pool1_argmax);
            free(feat2); free(latent); free(pool2_argmax);
            free(feat3); free(up1); free(feat4); free(up2);
            free(feat1_relu); free(feat2_relu); free(feat3_relu); free(feat4_relu);
        }
    };

    // forward single batch
    void forward_batch(const float* input_batch, float* output_batch, Activations &act, int N) {
        // For each sample in batch, do: conv1 -> relu -> pool -> conv2 -> relu -> pool -> conv3 -> relu -> up -> conv4 -> relu -> up -> conv5
        int in_img_size = IMG_C * IMG_H * IMG_W;
        int feat1_size = F1 * IMG_H * IMG_W;
        int pool1_size = F1 * (IMG_H/2) * (IMG_W/2);
        int feat2_size = F2 * (IMG_H/2) * (IMG_W/2);
        int latent_size = F2 * (IMG_H/4) * (IMG_W/4);
        int feat3_size = latent_size;
        int up1_size = F2 * (IMG_H/2) * (IMG_W/2);
        int feat4_size = F1 * (IMG_H/2) * (IMG_W/2);
        int up2_size = F1 * IMG_H * IMG_W;
        int out_img_size = IMG_C * IMG_H * IMG_W;

        // zero outputs
        for (int i=0;i<N*out_img_size;++i) output_batch[i]=0.0f;

        // per-sample operations (can parallelize)
        #pragma omp parallel for
        for (int n=0;n<N;++n) {
            const float* inptr = input_batch + n * in_img_size;
            float* feat1ptr = act.feat1 + n * feat1_size;
            float* feat1_relu_ptr = act.feat1_relu + n * feat1_size;
            float* pool1ptr = act.pool1 + n * pool1_size;
            int* pool1_arg = act.pool1_argmax + n * pool1_size;
            // conv1: use im2col on inptr, conv1.W shape out_c x (in_c*k*k)
            // prepare col
            im2col(inptr, conv1.in_c, conv1.Hin, conv1.Win, conv1.k, conv1.pad, conv1.stride, conv1.col);
            // gemm: W * col -> out (out_c x (Hout*Wout))
            int M = conv1.out_c;
            int K = conv1.in_c * conv1.k * conv1.k;
            int Ncol = conv1.Hout * conv1.Wout;
            // conv1.col is K x Ncol
            // conv1.W is stored as out_c * K
            // perform: out = W * col  => result size M x Ncol
            float* tmp_out = (float*) xmalloc(sizeof(float) * M * Ncol);
            gemm(M, Ncol, K, conv1.W, false, conv1.col, false, tmp_out);
            // add bias and write to feat1ptr
            for (int oc=0; oc<M; ++oc)
                for (int j=0;j<Ncol;++j)
                    feat1ptr[oc * conv1.Hout * conv1.Wout + j] = tmp_out[oc * Ncol + j] + conv1.b[oc];
            free(tmp_out);
            // copy to pre-relu buffer
            memcpy(feat1_relu_ptr, feat1ptr, sizeof(float)*feat1_size);
            // relu inplace
            relu_forward_inplace(feat1ptr, feat1_size);
            // pool1
            maxpool2x2_forward_with_argmax(feat1ptr, F1, IMG_H, IMG_W, pool1ptr, pool1_arg);

            // conv2 (input=pool1)
            const float* inptr2 = pool1ptr;
            float* feat2ptr = act.feat2 + n * feat2_size;
            float* feat2_relu_ptr = act.feat2_relu + n * feat2_size;
            // im2col on pool1 region (F1,16,16) using conv2.col (its buffer sized)
            im2col(inptr2, conv2.in_c, conv2.Hin, conv2.Win, conv2.k, conv2.pad, conv2.stride, conv2.col);
            int M2 = conv2.out_c;
            int K2 = conv2.in_c * conv2.k * conv2.k;
            int Ncol2 = conv2.Hout * conv2.Wout;
            float* tmp2 = (float*) xmalloc(sizeof(float) * M2 * Ncol2);
            gemm(M2, Ncol2, K2, conv2.W, false, conv2.col, false, tmp2);
            for (int oc=0; oc<M2; ++oc)
                for (int j=0;j<Ncol2;++j)
                    feat2ptr[oc * Ncol2 + j] = tmp2[oc * Ncol2 + j] + conv2.b[oc];
            free(tmp2);
            memcpy(feat2_relu_ptr, feat2ptr, sizeof(float)*feat2_size);
            relu_forward_inplace(feat2ptr, feat2_size);
            // pool2 -> latent
            maxpool2x2_forward_with_argmax(feat2ptr, F2, IMG_H/2, IMG_W/2, act.latent + n*latent_size, act.pool2_argmax + n * (F2 * (IMG_H/4) * (IMG_W/4)));

            // conv3 on latent
            const float* inptr3 = act.latent + n*latent_size;
            float* feat3ptr = act.feat3 + n*feat3_size;
            float* feat3_relu_ptr = act.feat3_relu + n*feat3_size;
            im2col(inptr3, conv3.in_c, conv3.Hin, conv3.Win, conv3.k, conv3.pad, conv3.stride, conv3.col);
            int M3 = conv3.out_c;
            int K3 = conv3.in_c * conv3.k * conv3.k;
            int Ncol3 = conv3.Hout * conv3.Wout;
            float* tmp3 = (float*) xmalloc(sizeof(float) * M3 * Ncol3);
            gemm(M3, Ncol3, K3, conv3.W, false, conv3.col, false, tmp3);
            for (int oc=0; oc<M3; ++oc)
                for (int j=0;j<Ncol3;++j)
                    feat3ptr[oc * Ncol3 + j] = tmp3[oc * Ncol3 + j] + conv3.b[oc];
            free(tmp3);
            memcpy(feat3_relu_ptr, feat3ptr, sizeof(float)*feat3_size);
            relu_forward_inplace(feat3ptr, feat3_size);
            // upsample -> up1
            upsample2x_forward(feat3ptr, F2, IMG_H/4, IMG_W/4, act.up1 + n*up1_size);

            // conv4 on up1
            const float* inptr4 = act.up1 + n*up1_size;
            float* feat4ptr = act.feat4 + n*feat4_size;
            float* feat4_relu_ptr = act.feat4_relu + n*feat4_size;
            im2col(inptr4, conv4.in_c, conv4.Hin, conv4.Win, conv4.k, conv4.pad, conv4.stride, conv4.col);
            int M4 = conv4.out_c;
            int K4 = conv4.in_c * conv4.k * conv4.k;
            int Ncol4 = conv4.Hout * conv4.Wout;
            float* tmp4 = (float*) xmalloc(sizeof(float) * M4 * Ncol4);
            gemm(M4, Ncol4, K4, conv4.W, false, conv4.col, false, tmp4);
            for (int oc=0; oc<M4; ++oc)
                for (int j=0;j<Ncol4;++j)
                    feat4ptr[oc * Ncol4 + j] = tmp4[oc * Ncol4 + j] + conv4.b[oc];
            free(tmp4);
            memcpy(feat4_relu_ptr, feat4ptr, sizeof(float)*feat4_size);
            relu_forward_inplace(feat4ptr, feat4_size);
            // upsample -> up2
            upsample2x_forward(feat4ptr, F1, IMG_H/2, IMG_W/2, act.up2 + n*up2_size);

            // conv5 on up2 -> output image
            const float* inptr5 = act.up2 + n*up2_size;
            float* outptr = output_batch + n * out_img_size;
            im2col(inptr5, conv5.in_c, conv5.Hin, conv5.Win, conv5.k, conv5.pad, conv5.stride, conv5.col);
            int M5 = conv5.out_c; // 3
            int K5 = conv5.in_c * conv5.k * conv5.k;
            int Ncol5 = conv5.Hout * conv5.Wout;
            float* tmp5 = (float*) xmalloc(sizeof(float) * M5 * Ncol5);
            gemm(M5, Ncol5, K5, conv5.W, false, conv5.col, false, tmp5);
            for (int oc=0; oc<M5; ++oc)
                for (int j=0;j<Ncol5;++j)
                    outptr[oc * Ncol5 + j] = tmp5[oc * Ncol5 + j] + conv5.b[oc];
            free(tmp5);
            // no activation at output (we use MSE)
        }
    }

    // backward for one batch: given input_batch, output_batch, act, and grad_output(dL/doutput) compute grads and return grad_input (not needed for data)
    // We'll accumulate conv.dW and conv.db in convX.dW / .db (pre-initialized to zero), and compute grads to propagate
    void backward_batch(const float* input_batch, const float* output_batch, const float* target_batch, Activations &act, int N) {
        // compute dL/dout = 2*(out - target)/numel
        int out_img_size = IMG_C * IMG_H * IMG_W;
        int total_elems = N * out_img_size;
        // gradient w.r.t output batch
        float* grad_out = (float*) xmalloc(sizeof(float) * N * out_img_size);
        for (int i=0;i<total_elems;++i) grad_out[i] = 2.0f * (output_batch[i] - target_batch[i]) / float(total_elems);

        // zero grads
        conv1.zero_grads(); conv2.zero_grads(); conv3.zero_grads(); conv4.zero_grads(); conv5.zero_grads();

        // allocate stage gradients per sample as needed
        int in_img_size = IMG_C * IMG_H * IMG_W;
        int feat1_size = F1 * IMG_H * IMG_W;
        int pool1_size = F1 * (IMG_H/2) * (IMG_W/2);
        int feat2_size = F2 * (IMG_H/2) * (IMG_W/2);
        int latent_size = F2 * (IMG_H/4) * (IMG_W/4);
        int feat3_size = latent_size;
        int up1_size = F2 * (IMG_H/2) * (IMG_W/2);
        int feat4_size = F1 * (IMG_H/2) * (IMG_W/2);
        int up2_size = F1 * IMG_H * IMG_W;

        // per-sample backprop (accumulate into convX.dW, convX.db)
        #pragma omp parallel for
        for (int n=0;n<N;++n) {
            // allocate per-thread temporaries dynamically
            float* grad_up2 = (float*) xmalloc(sizeof(float) * up2_size);
            float* grad_feat4 = (float*) xmalloc(sizeof(float) * feat4_size);
            float* grad_up1 = (float*) xmalloc(sizeof(float) * up1_size);
            float* grad_feat3 = (float*) xmalloc(sizeof(float) * feat3_size);
            float* grad_latent = (float*) xmalloc(sizeof(float) * latent_size);
            float* grad_feat2 = (float*) xmalloc(sizeof(float) * feat2_size);
            float* grad_pool1 = (float*) xmalloc(sizeof(float) * pool1_size);
            float* grad_feat1 = (float*) xmalloc(sizeof(float) * feat1_size);
            float* grad_input = (float*) xmalloc(sizeof(float) * in_img_size);

            // dL/dout for this sample
            const float* dout_sample = grad_out + n * out_img_size;
            // Backprop conv5: up2 -> output
            // compute im2col on up2 input to get col, but for dW we need col. conv5.col contains last forward im2col for each layer but per-sample buffer belongs to conv5.col (shared) so careful: forward wrote conv5.col for last sample but might have been overwritten in parallel; safer to recompute im2col for the current sample.
            const float* up2_in = act.up2 + n * up2_size;
            im2col(up2_in, conv5.in_c, conv5.Hin, conv5.Win, conv5.k, conv5.pad, conv5.stride, conv5.col);
            int M5 = conv5.out_c;
            int K5 = conv5.in_c * conv5.k * conv5.k;
            int Ncol5 = conv5.Hout * conv5.Wout;
            // grad_out for conv5 is dout_sample shaped (out_c x Ncol5)
            // dW5 += grad_out_sample * col^T  => (M5 x Ncol5) * (Ncol5 x K5) = M5 x K5
            // First reorganize dout_sample to matrix (M5 x Ncol5)
            // We'll compute dW and db directly
            // db
            for (int oc=0; oc<M5; ++oc) {
                float s=0.0f;
                for (int j=0;j<Ncol5;++j) s += dout_sample[oc * Ncol5 + j];
                #pragma omp atomic
                conv5.db[oc] += s;
            }
            // dW
            // dW[oc, k] += sum_j dout[oc,j] * col[k, j]
            for (int oc=0; oc<M5; ++oc) {
                for (int kidx=0; kidx<K5; ++kidx) {
                    float s=0.0f;
                    for (int j=0;j<Ncol5;++j) s += dout_sample[oc * Ncol5 + j] * conv5.col[kidx * Ncol5 + j];
                    // atomic add to conv5.dW[oc*K5 + kidx]
                    #pragma omp atomic
                    conv5.dW[oc * K5 + kidx] += s;
                }
            }
            // compute grad_up2 = W^T * dout (shape K5 x Ncol5 -> then col2im)
            // W is M5 x K5, dout is M5 x Ncol5
            // compute temp = W^T * dout  => K5 x Ncol5
            float* temp = (float*) xmalloc(sizeof(float) * K5 * Ncol5);
            // temp = W^T * dout
            for (int kidx=0;kidx<K5;++kidx) {
                for (int j=0;j<Ncol5;++j) {
                    float s=0.0f;
                    for (int oc=0; oc<M5; ++oc) s += conv5.W[oc * K5 + kidx] * dout_sample[oc * Ncol5 + j];
                    temp[kidx * Ncol5 + j] = s;
                }
            }
            // col2im -> grad_up2 spatial
            col2im(temp, conv5.in_c, conv5.Hin, conv5.Win, conv5.k, conv5.pad, conv5.stride, grad_up2);
            free(temp);

            // upsample backward: grad_feat4 from grad_up2
            upsample2x_backward(grad_up2, F1, IMG_H/2, IMG_W/2, grad_feat4);

            // conv4 backward (up1 -> feat4)
            // recompute im2col for up1 input
            const float* up1_in = act.up1 + n * up1_size;
            im2col(up1_in, conv4.in_c, conv4.Hin, conv4.Win, conv4.k, conv4.pad, conv4.stride, conv4.col);
            int M4 = conv4.out_c;
            int K4 = conv4.in_c * conv4.k * conv4.k;
            int Ncol4 = conv4.Hout * conv4.Wout;
            // db4
            for (int oc=0; oc<M4; ++oc) {
                float s=0.0f;
                for (int j=0;j<Ncol4;++j) s += grad_feat4[oc * Ncol4 + j];
                #pragma omp atomic
                conv4.db[oc] += s;
            }
            // dW4
            for (int oc=0; oc<M4; ++oc) {
                for (int kidx=0; kidx<K4; ++kidx) {
                    float s=0.0f;
                    for (int j=0;j<Ncol4;++j) s += grad_feat4[oc * Ncol4 + j] * conv4.col[kidx * Ncol4 + j];
                    #pragma omp atomic
                    conv4.dW[oc * K4 + kidx] += s;
                }
            }
            // grad_up1 = W4^T * grad_feat4 -> temp2 -> col2im
            float* temp2 = (float*) xmalloc(sizeof(float) * K4 * Ncol4);
            for (int kidx=0;kidx<K4;++kidx) {
                for (int j=0;j<Ncol4;++j) {
                    float s=0;
                    for (int oc=0; oc<M4; ++oc) s += conv4.W[oc * K4 + kidx] * grad_feat4[oc * Ncol4 + j];
                    temp2[kidx * Ncol4 + j] = s;
                }
            }
            col2im(temp2, conv4.in_c, conv4.Hin, conv4.Win, conv4.k, conv4.pad, conv4.stride, grad_up1);
            free(temp2);

            // upsample backward: grad_feat3 from grad_up1
            upsample2x_backward(grad_up1, F2, IMG_H/4, IMG_W/4, grad_feat3);

            // conv3 backward (latent -> feat3)
            const float* latent_in = act.latent + n * latent_size;
            im2col(latent_in, conv3.in_c, conv3.Hin, conv3.Win, conv3.k, conv3.pad, conv3.stride, conv3.col);
            int M3 = conv3.out_c; int K3 = conv3.in_c * conv3.k * conv3.k; int Ncol3 = conv3.Hout * conv3.Wout;
            // db3
            for (int oc=0; oc<M3; ++oc) {
                float s=0;
                for (int j=0;j<Ncol3;++j) s += grad_feat3[oc * Ncol3 + j];
                #pragma omp atomic
                conv3.db[oc] += s;
            }
            for (int oc=0; oc<M3; ++oc) {
                for (int kidx=0;kidx<K3;++kidx) {
                    float s=0;
                    for (int j=0;j<Ncol3;++j) s += grad_feat3[oc * Ncol3 + j] * conv3.col[kidx * Ncol3 + j];
                    #pragma omp atomic
                    conv3.dW[oc * K3 + kidx] += s;
                }
            }
            float* temp3 = (float*) xmalloc(sizeof(float) * K3 * Ncol3);
            for (int kidx=0;kidx<K3;++kidx) {
                for (int j=0;j<Ncol3;++j) {
                    float s=0;
                    for (int oc=0; oc<M3; ++oc) s += conv3.W[oc * K3 + kidx] * grad_feat3[oc * Ncol3 + j];
                    temp3[kidx * Ncol3 + j] = s;
                }
            }
            col2im(temp3, conv3.in_c, conv3.Hin, conv3.Win, conv3.k, conv3.pad, conv3.stride, grad_latent);
            free(temp3);

            // pool2 backward: grad_feat2 from grad_latent using argmax
            maxpool2x2_backward_with_argmax(grad_latent, F2, IMG_H/2, IMG_W/2, act.pool2_argmax + n*(F2*(IMG_H/4)*(IMG_W/4)), grad_feat2);

            // relu2 backward: pre-relu stored in feat2_relu
            relu_backward_inplace(grad_feat2, act.feat2_relu + n*feat2_size, feat2_size);

            // conv2 backward (pool1 -> feat2)
            const float* pool1_in = act.pool1 + n * pool1_size;
            im2col(pool1_in, conv2.in_c, conv2.Hin, conv2.Win, conv2.k, conv2.pad, conv2.stride, conv2.col);
            int M2 = conv2.out_c; int K2 = conv2.in_c * conv2.k * conv2.k; int Ncol2 = conv2.Hout * conv2.Wout;
            for (int oc=0; oc<M2; ++oc) {
                float s=0;
                for (int j=0;j<Ncol2;++j) s += grad_feat2[oc * Ncol2 + j];
                #pragma omp atomic
                conv2.db[oc] += s;
            }
            for (int oc=0; oc<M2; ++oc) {
                for (int kidx=0;kidx<K2;++kidx) {
                    float s=0;
                    for (int j=0;j<Ncol2;++j) s += grad_feat2[oc * Ncol2 + j] * conv2.col[kidx * Ncol2 + j];
                    #pragma omp atomic
                    conv2.dW[oc * K2 + kidx] += s;
                }
            }
            float* temp4 = (float*) xmalloc(sizeof(float) * K2 * Ncol2);
            for (int kidx=0;kidx<K2;++kidx) {
                for (int j=0;j<Ncol2;++j) {
                    float s=0;
                    for (int oc=0; oc<M2; ++oc) s += conv2.W[oc * K2 + kidx] * grad_feat2[oc * Ncol2 + j];
                    temp4[kidx * Ncol2 + j] = s;
                }
            }
            float* grad_pool1_spatial = (float*) xmalloc(sizeof(float) * pool1_size);
            col2im(temp4, conv2.in_c, conv2.Hin, conv2.Win, conv2.k, conv2.pad, conv2.stride, grad_pool1_spatial);
            free(temp4);

            // pool1 backward
            maxpool2x2_backward_with_argmax(grad_pool1_spatial, F1, IMG_H, IMG_W, act.pool1_argmax + n*(F1*(IMG_H/2)*(IMG_W/2)), grad_feat1);

            // relu1 backward
            relu_backward_inplace(grad_feat1, act.feat1_relu + n*feat1_size, feat1_size);

            // conv1 backward (input -> feat1)
            im2col(input_batch + n*in_img_size, conv1.in_c, conv1.Hin, conv1.Win, conv1.k, conv1.pad, conv1.stride, conv1.col);
            int M1 = conv1.out_c; int K1 = conv1.in_c * conv1.k * conv1.k; int Ncol1 = conv1.Hout * conv1.Wout;
            for (int oc=0; oc<M1; ++oc) {
                float s=0;
                for (int j=0;j<Ncol1;++j) s += grad_feat1[oc * Ncol1 + j];
                #pragma omp atomic
                conv1.db[oc] += s;
            }
            for (int oc=0; oc<M1; ++oc) {
                for (int kidx=0;kidx<K1;++kidx) {
                    float s=0;
                    for (int j=0;j<Ncol1;++j) s += grad_feat1[oc * Ncol1 + j] * conv1.col[kidx * Ncol1 + j];
                    #pragma omp atomic
                    conv1.dW[oc * K1 + kidx] += s;
                }
            }
            float* temp5 = (float*) xmalloc(sizeof(float) * K1 * Ncol1);
            for (int kidx=0;kidx<K1;++kidx) {
                for (int j=0;j<Ncol1;++j) {
                    float s=0;
                    for (int oc=0; oc<M1; ++oc) s += conv1.W[oc * K1 + kidx] * grad_feat1[oc * Ncol1 + j];
                    temp5[kidx * Ncol1 + j] = s;
                }
            }
            col2im(temp5, conv1.in_c, conv1.Hin, conv1.Win, conv1.k, conv1.pad, conv1.stride, grad_input);
            free(temp5);

            // free sample temporaries
            free(grad_up2); free(grad_feat4); free(grad_up1); free(grad_feat3); free(grad_latent);
            free(grad_feat2); free(grad_pool1); free(grad_feat1); free(grad_input);
        } // n

        free(grad_out);
    }

    // SGD update: divide grads by batch size
    void sgd_update(float lr, int batch_size) {
        // conv1
        {
            int K1 = conv1.in_c * conv1.k * conv1.k;
            size_t wsize = (size_t)conv1.out_c * K1;
            float scale = 1.0f / batch_size;
            for (size_t i=0;i<wsize;++i) conv1.W[i] -= lr * conv1.dW[i] * scale;
            for (int i=0;i<conv1.out_c;++i) conv1.b[i] -= lr * conv1.db[i] * scale;
        }
        // conv2
        {
            int K2 = conv2.in_c * conv2.k * conv2.k;
            size_t wsize = (size_t)conv2.out_c * K2;
            float scale = 1.0f / batch_size;
            for (size_t i=0;i<wsize;++i) conv2.W[i] -= lr * conv2.dW[i] * scale;
            for (int i=0;i<conv2.out_c;++i) conv2.b[i] -= lr * conv2.db[i] * scale;
        }
        // conv3
        {
            int K3 = conv3.in_c * conv3.k * conv3.k;
            size_t wsize = (size_t)conv3.out_c * K3;
            float scale = 1.0f / batch_size;
            for (size_t i=0;i<wsize;++i) conv3.W[i] -= lr * conv3.dW[i] * scale;
            for (int i=0;i<conv3.out_c;++i) conv3.b[i] -= lr * conv3.db[i] * scale;
        }
        // conv4
        {
            int K4 = conv4.in_c * conv4.k * conv4.k;
            size_t wsize = (size_t)conv4.out_c * K4;
            float scale = 1.0f / batch_size;
            for (size_t i=0;i<wsize;++i) conv4.W[i] -= lr * conv4.dW[i] * scale;
            for (int i=0;i<conv4.out_c;++i) conv4.b[i] -= lr * conv4.db[i] * scale;
        }
        // conv5
        {
            int K5 = conv5.in_c * conv5.k * conv5.k;
            size_t wsize = (size_t)conv5.out_c * K5;
            float scale = 1.0f / batch_size;
            for (size_t i=0;i<wsize;++i) conv5.W[i] -= lr * conv5.dW[i] * scale;
            for (int i=0;i<conv5.out_c;++i) conv5.b[i] -= lr * conv5.db[i] * scale;
        }
    }

    // save weights to file
    void save_weights(const string &fname) {
        FILE* f = fopen(fname.c_str(),"wb");
        if (!f) { cerr<<"Cannot open "<<fname<<" for writing\n"; return; }
        // write each conv: dims + data
        auto write_conv = [&](ConvLayer &c) {
            fwrite(&c.in_c, sizeof(int), 1, f);
            fwrite(&c.out_c, sizeof(int), 1, f);
            fwrite(&c.k, sizeof(int), 1, f);
            int wcount = c.out_c * c.in_c * c.k * c.k;
            fwrite(c.W, sizeof(float), wcount, f);
            fwrite(c.b, sizeof(float), c.out_c, f);
        };
        write_conv(conv1); write_conv(conv2); write_conv(conv3); write_conv(conv4); write_conv(conv5);
        fclose(f);
        cout<<"Weights saved to "<<fname<<"\n";
    }

    void load_weights(const string &fname) {
        FILE* f = fopen(fname.c_str(),"rb");
        if (!f) { cerr<<"Cannot open "<<fname<<" for reading\n"; return; }
        auto read_conv = [&](ConvLayer &c) {
            int in_c2, out_c2, k2;
            fread(&in_c2, sizeof(int), 1, f);
            fread(&out_c2, sizeof(int), 1, f);
            fread(&k2, sizeof(int), 1, f);
            if (in_c2 != c.in_c || out_c2 != c.out_c || k2 != c.k) {
                cerr<<"Weight file mismatch\n"; exit(1);
            }
            int wcount = c.out_c * c.in_c * c.k * c.k;
            fread(c.W, sizeof(float), wcount, f);
            fread(c.b, sizeof(float), c.out_c, f);
        };
        read_conv(conv1); read_conv(conv2); read_conv(conv3); read_conv(conv4); read_conv(conv5);
        fclose(f);
        cout<<"Weights loaded from "<<fname<<"\n";
    }

    // method to extract latent features for given single image (C,H,W) input
    // output: preallocated vector of size F2 * 8 * 8
    void extract_feature_single(const float* input_img, float* out_latent) {
        // conv1
        float* col1 = conv1.col;
        im2col(input_img, conv1.in_c, conv1.Hin, conv1.Win, conv1.k, conv1.pad, conv1.stride, col1);
        int M = conv1.out_c; int K = conv1.in_c*conv1.k*conv1.k; int Ncol = conv1.Hout*conv1.Wout;
        float* tmp = (float*) xmalloc(sizeof(float) * M * Ncol);
        gemm(M, Ncol, K, conv1.W, false, col1, false, tmp);
        vector<float> feat1(M*Ncol);
        for (int oc=0; oc<M; ++oc) for (int j=0;j<Ncol;++j) feat1[oc*Ncol+j] = tmp[oc*Ncol+j] + conv1.b[oc];
        free(tmp);
        // relu
        for (int i=0;i<M*Ncol;++i) if (feat1[i]<0) feat1[i]=0;
        // pool1
        vector<float> pool1(F1 * (IMG_H/2) * (IMG_W/2));
        vector<int> pool1_arg(F1 * (IMG_H/2) * (IMG_W/2));
        maxpool2x2_forward_with_argmax(feat1.data(), F1, IMG_H, IMG_W, pool1.data(), pool1_arg.data());
        // conv2 on pool1
        im2col(pool1.data(), conv2.in_c, conv2.Hin, conv2.Win, conv2.k, conv2.pad, conv2.stride, conv2.col);
        int M2=conv2.out_c; int K2=conv2.in_c*conv2.k*conv2.k; int Ncol2=conv2.Hout*conv2.Wout;
        float* tmp2 = (float*) xmalloc(sizeof(float) * M2 * Ncol2);
        gemm(M2, Ncol2, K2, conv2.W, false, conv2.col, false, tmp2);
        vector<float> feat2(M2 * Ncol2);
        for (int oc=0; oc<M2; ++oc) for (int j=0;j<Ncol2;++j) feat2[oc*Ncol2+j] = tmp2[oc*Ncol2+j] + conv2.b[oc];
        free(tmp2);
        for (int i=0;i<M2*Ncol2;++i) if (feat2[i]<0) feat2[i]=0;
        std::vector<int> argmax(F2 * (IMG_H/4) * (IMG_W/4));
        // pool2 -> latent
        maxpool2x2_forward_with_argmax(feat2.data(), F2, IMG_H/2, IMG_W/2, out_latent, argmax.data());
    }
};

// ------------------ Training loop ------------------
int main(int argc, char** argv) {
    srand(1234);
    if (argc < 2) {
        cout << "Usage: " << argv[0] << " data_batch_1.bin [data_batch_2.bin ...] [weights_out.bin]\n";
        cout << "Example: ./autoencoder data/data_batch_1.bin data/data_batch_2.bin weights_final.bin\n";
        return 0;
    }
    vector<string> files;
    for (int i=1;i<argc-1;++i) files.push_back(argv[i]);
    string weights_out = "ae_weights.bin";
    if (argc >= 3) weights_out = string(argv[argc-1]);

    int N;
    vector<float> dataset = load_cifar_batches(files, N);
    if (N < BATCH_SIZE) {
        cerr << "Not enough images for batch size " << BATCH_SIZE << "\n";
        return 1;
    }
    AutoEncoder ae;
    ae.init();

    // allocate buffers for batch
    int in_img_size = IMG_C * IMG_H * IMG_W;
    int out_img_size = in_img_size;
    float* input_batch = (float*) xmalloc(sizeof(float) * BATCH_SIZE * in_img_size);
    float* output_batch = (float*) xmalloc(sizeof(float) * BATCH_SIZE * out_img_size);
    AutoEncoder::Activations act; act.alloc(BATCH_SIZE);

    int steps_per_epoch = N / BATCH_SIZE;
    cout << "Starting training: epochs="<<EPOCHS<<" steps_per_epoch="<<steps_per_epoch<<" batch_size="<<BATCH_SIZE<<"\n";

    for (int epoch=0; epoch<EPOCHS; ++epoch) {
        clock_t t0 = clock();
        double epoch_loss = 0.0;
        for (int step=0; step<steps_per_epoch; ++step) {
            int offset = (step * BATCH_SIZE) % N;
            // fill input_batch
            memcpy(input_batch, dataset.data() + offset * in_img_size, sizeof(float) * BATCH_SIZE * in_img_size);

            // forward
            ae.forward_batch(input_batch, output_batch, act, BATCH_SIZE);
            // compute loss (MSE)
            double loss = 0.0;
            int total = BATCH_SIZE * out_img_size;
            for (int i=0;i<total;++i) {
                double d = output_batch[i] - input_batch[i];
                loss += d*d;
            }
            loss /= total;
            epoch_loss += loss;

            // backward
            ae.backward_batch(input_batch, output_batch, input_batch, act, BATCH_SIZE);

            // update
            ae.sgd_update(LR, BATCH_SIZE);

            if ((step % 10) == 0) {
                cout << "Epoch " << epoch+1 << " Step " << step << "/" << steps_per_epoch << " Loss: " << loss << "\n";
            }
        }
        clock_t t1 = clock();
        double elapsed = double(t1 - t0) / CLOCKS_PER_SEC;
        cout << "Epoch " << epoch+1 << " avg loss: " << (epoch_loss/steps_per_epoch) << " time: " << elapsed << "s\n";
    }

    ae.save_weights(weights_out);

    // free
    act.free_all();
    free(input_batch); free(output_batch);
    ae.free_all();
    return 0;
}
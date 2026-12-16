__global__ void lif_leak(const double* v, const double* vleak, double k, double* out, int n){
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ out[i] = v[i] + (vleak[i]-v[i])*k; }
}

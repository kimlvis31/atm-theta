// Prepare only input-dependent direction candidates, validity and extrema.
// Direction, reversal, AF, EP, rounded PSAR and counters remain serial.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real high=k[i*KS+3],low=k[i*KS+4];
    scratch[i]=NA;scratch[N+i]=NA;scratch[2*N+i]=0;scratch[3*N+i]=NA;scratch[4*N+i]=0;
    if(i+offset<1) return;
    real ph=k[(i-1)*KS+3],pl=k[(i-1)*KS+4];
    bool valid=!isnan(high)&&!isnan(low)&&!isnan(ph)&&!isnan(pl);
    scratch[2*N+i]=valid;
    real up=ph<=high?high-ph:(real)0,down=low<=pl?pl-low:(real)0;
    scratch[3*N+i]=down<=up?(real)1:(real)0;
    if(i+offset<2) return;
    real ph2=k[(i-2)*KS+3],pl2=k[(i-2)*KS+4];
    scratch[i]=fmax(ph,ph2);scratch[N+i]=fmin(pl,pl2);
    scratch[4*N+i]=valid&&!isnan(ph2)&&!isnan(pl2);
}

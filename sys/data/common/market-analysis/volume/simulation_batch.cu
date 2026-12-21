#ifndef ATM_BATCH_PARALLEL
// Each logical job owns a ragged history and its recurrence state.
// batch_one is the module's canonical continuation body, without a thread gate.
extern "C" __global__ void indicator_batch(const long long *jobs, int count) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    int job=thread/4;
    if(job>=count) return;
    const long long *info=jobs+job*9;
    const real *k=reinterpret_cast<const real *>(info[0]);
    real *out=reinterpret_cast<real *>(info[1]);
    double *state=reinterpret_cast<double *>(info[2]);
    const real *parameters=reinterpret_cast<const real *>(info[3]);
    int bars=(int)info[4], stride=(int)info[5];
    int field=thread%4;
    batch_one(k,0,0,0,out,bars,stride,0,0,0,parameters,state,
              (int)info[6],(int)info[7],field);
}

#else
#define BATCH_STAGE_INPUTS const long long *jobs, const long long *tiles, int count
#define BATCH_LOAD_JOB \
    const long long *info=jobs+job*9; \
    const real *k=reinterpret_cast<const real *>(info[0]); \
    real *out=reinterpret_cast<real *>(info[1]); \
    double *state=reinterpret_cast<double *>(info[2]); \
    const real *parameters=reinterpret_cast<const real *>(info[3]); \
    int bars=(int)info[4],stride=(int)info[5]; \
    real *scratch=reinterpret_cast<real *>(info[8]);
#define BATCH_CALL(stage,index) \
    stage(k,0,0,0,out,bars,stride,0,0,0,parameters,state, \
          (int)info[6],(int)info[7],scratch,index)

extern "C" __global__ void indicator_batch_parallel_prepare(BATCH_STAGE_INPUTS) {
    if(blockIdx.x>=count) return;
    int job=(int)tiles[blockIdx.x*2];
    int index=(int)tiles[blockIdx.x*2+1]+threadIdx.x;
    BATCH_LOAD_JOB
    BATCH_CALL(parallel_prepare,index);
}

extern "C" __global__ void indicator_batch_parallel_recurrence(BATCH_STAGE_INPUTS) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    int job=thread/4,index=thread%4;
    if(job>=count) return;
    BATCH_LOAD_JOB
    BATCH_CALL(parallel_recurrence,index);
}

extern "C" __global__ void indicator_batch_parallel_finalize(BATCH_STAGE_INPUTS) {
    if(blockIdx.x>=count) return;
    int job=(int)tiles[blockIdx.x*2];
    int index=(int)tiles[blockIdx.x*2+1]+threadIdx.x;
    BATCH_LOAD_JOB
    BATCH_CALL(parallel_finalize,index);
}
#endif

#include <stdlib.h>
#include <string.h>
#include "scs.h"
#include "cones.h"
#include "util.h"
#include "linsys/amatrix.h"
int run_sdp(long long m,long long n,long long *ap,long long *ai,double *ax,
            double *b,double *c,long long nf,long long nl,long long ns,long long *sizes,
            double *out,double *diagnostics,long long maxiter,double milliseconds) {
    ScsData *d=scs_init_data(); ScsSolution *sol=scs_init_sol(); ScsInfo *info=scs_init_info();
    ScsAMatrix A={0}; A.m=m; A.n=n; A.p=(scs_int*)ap; A.i=(scs_int*)ai; A.x=ax;
    d->m=m; d->n=n; d->A=&A; d->b=b; d->c=c;
    d->stgs->eps=1e-7; d->stgs->max_iters=maxiter; d->stgs->verbose=1;
    d->stgs->max_time_milliseconds=milliseconds; d->stgs->do_record_progress=0;
    ScsCone k={0}; k.f=nf;k.l=nl;k.s=(scs_int*)sizes;k.ssize=ns;
    int status=scs(d,&k,sol,info);
    if(sol->x)memcpy(out,sol->x,n*sizeof(double));
    diagnostics[0]=status;diagnostics[1]=info->iter;diagnostics[2]=info->resPri;
    diagnostics[3]=info->resDual;diagnostics[4]=info->relGap;
    printf("BRIDGE_STATUS %d %s iter %lld residual %.12g %.12g\n",status,info->status,(long long)info->iter,info->resPri,info->resDual);
    fflush(stdout);
    scs_free_sol(sol);scs_free_info(info);d->A=NULL;d->b=NULL;d->c=NULL;scs_free_data(d);
    return status;
}

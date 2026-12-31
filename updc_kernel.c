/* Exact detector footprints on an affine tangent plane. Cached, real-valued
   even optical PSF spectra, paired FFTW forward and adjoint. */
#include "overlap.c"
#include <fftw3.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
/* xy=detector centers on fine grid; J maps detector displacements onto fine coordinates */
int detector_weights(int n,int count,double *xy,double *J,int *valid,int *row,int *pix,double *wt,int maxelts){
 int kept=0,idx=0;row[0]=0;
 double area=fabs(J[0]*J[3]-J[1]*J[2]);
 for(int j=0;j<count;j++){
  double x=xy[2*j],y=xy[2*j+1];
  double a=.5*(fabs(J[0])+fabs(J[1])),b=.5*(fabs(J[2])+fabs(J[3]));
  if(x-a<-.5||y-b<-.5||x+a>=n-.5||y+b>=n-.5)continue;
  valid[kept]=j;
  for(int iy=floor(y-b+.5);iy<=floor(y+b+.5);iy++)
   for(int ix=floor(x-a+.5);ix<=floor(x+a+.5);ix++){
    Pt f[16],g[16];
    for(int z=0;z<4;z++){
     double dx=(z==1||z==2)?.5:-.5,dy=z>=2?.5:-.5;
     f[z]=(Pt){x-ix+J[0]*dx+J[1]*dy,y-iy+J[2]*dx+J[3]*dy};
    }
    int m=clip(f,4,g,0,-.5,1);
    m=clip(g,m,f,0,.5,-1);m=clip(f,m,g,1,-.5,1);m=clip(g,m,f,1,.5,-1);
    if(m<3)continue;
    double ar=0;
    for(int u=0;u<m;u++)ar+=cross(f[u],f[(u+1)%m]);
    if(ar!=0.){
     if(idx>=maxelts)return -1;
     pix[idx]=iy*n+ix;wt[idx++]=fabs(ar)*.5/area;
    }
   }
  row[++kept]=idx;
 }
 return kept;
}
int iterate(int n,int nf,int *bounds,int *row,int *pix,double *wt,double *K,
 double *obs,double *delta,double *x,double *den,int steps,double *diagnostic){
 int N=n*n,nk=n*(n/2+1),err=0;
 double *tmp=fftw_alloc_real(N),*back=fftw_alloc_real(N);
 fftw_complex *fx=fftw_alloc_complex(nk),*fh=fftw_alloc_complex(nk),*sum=fftw_alloc_complex(nk);
 fftw_plan forward=fftw_plan_dft_r2c_2d(n,n,back,fh,FFTW_ESTIMATE);
 fftw_plan inverse=fftw_plan_dft_c2r_2d(n,n,fh,tmp,FFTW_ESTIMATE);
 if(!forward||!inverse)return -9;
 int first=den[0]<=0?0:1;
 const double norm=1./N;
 for(int it=first;it<=steps;it++){
  if(it){memcpy(back,x,N*sizeof(double));fftw_execute_dft_r2c(forward,back,fx);}
  memset(sum,0,sizeof(fftw_complex)*nk);
  double dev=0,low=1.e100;
  for(int i=0;i<nf;i++){
   double *h=K+nk*i;
   if(it){
    for(int k=0;k<nk;k++){
     fh[k][0]=fx[k][0]*h[k];fh[k][1]=fx[k][1]*h[k];
    }
    fftw_execute(inverse);
   }
   memset(back,0,sizeof(double)*N);
   for(int j=bounds[i];j<bounds[i+1];j++){
    int a=row[j],b=row[j+1];double ratio=1.;
    if(it){
     double pred=0.;
     for(int t=a;t<b;t++)pred+=wt[t]*tmp[pix[t]];
     pred=pred*norm+delta[i];
     if(!(pred>0.)||!isfinite(pred)){err=-2;goto done;}
     if(pred<low)low=pred;
     ratio=obs[j]/pred;
     if(it==steps)dev+=fabs(obs[j]-pred);
    }
    for(int t=a;t<b;t++)back[pix[t]]+=wt[t]*ratio;
   }
   fftw_execute(forward);
   for(int k=0;k<nk;k++){
    sum[k][0]+=fh[k][0]*h[k];sum[k][1]+=fh[k][1]*h[k];
   }
  }
  fftw_execute_dft_c2r(inverse,sum,tmp);
  for(int j=0;j<N;j++){
   if(!it){den[j]=tmp[j]*norm;if(!(den[j]>0.)){err=-3;goto done;}}
   else{
    x[j]*=(tmp[j]*norm)/den[j];
    if(!(x[j]>=0.)||!isfinite(x[j])){err=-4;goto done;}
   }
  }
  diagnostic[0]=low;diagnostic[1]=dev/bounds[nf];
 }
done:
 fftw_destroy_plan(forward);fftw_destroy_plan(inverse);
 fftw_free(tmp);fftw_free(back);fftw_free(fx);fftw_free(fh);fftw_free(sum);return err;
}

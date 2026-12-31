/* Pixel overlap of a rotated rectangular slab and its part of the inscribed ellipse.
   All pixel footprints are clipped in the frame of the group. */
#include <math.h>
typedef struct { double x,y; } Pt;
static double dot(Pt p,Pt q){return p.x*q.x+p.y*q.y;}
static double cross(Pt p,Pt q){return p.x*q.y-p.y*q.x;}
static Pt mix(Pt p,Pt q,double t){return (Pt){p.x+t*(q.x-p.x),p.y+t*(q.y-p.y)};}
static int clip(Pt *in,int n,Pt *out,int use_y,double bound,int sign){
    int k=0;
    for(int i=0;i<n;i++){
        Pt p=in[i],q=in[(i+1)%n];
        double a=sign*((use_y?p.y:p.x)-bound),b=sign*((use_y?q.y:q.x)-bound);
        if(a>=0)out[k++]=p;
        if((a>0&&b<0)||(a<0&&b>0))out[k++]=mix(p,q,a/(a-b));
    }
    return k;
}
/* Split each oriented edge at the unit circle, using triangle or sector area. */
static double diskedge(Pt p,Pt q){
    if(dot(p,p)<=1 && dot(q,q)<=1)return cross(p,q);
    Pt d={q.x-p.x,q.y-p.y};
    double a=dot(d,d),b=dot(p,d),c=dot(p,p)-1,D=b*b-a*c;
    if(a==0)return 0;
    double t[4]={0},total=0;int m=1;
    if(D>0){
        double u=(-b-sqrt(D))/a,v=(-b+sqrt(D))/a;
        if(u>0&&u<1)t[m++]=u;
        if(v>0&&v<1)t[m++]=v;
    }
    t[m++]=1;
    for(int i=1;i<m;i++){
        Pt x=mix(p,q,t[i-1]), y=mix(p,q,t[i]),mid=mix(x,y,.5);
        total+=dot(mid,mid)<1?cross(x,y):atan2(cross(x,y),dot(x,y));
    }
    return total;
}
void strips(int n,int nd,int slices,double x0,double y0,double ct,double st,
          double a,double b,double lo,double hi,double *edges,double *shift,double *ellipse,double *rect){
    int N=n*n;
    for(int t=0;t<nd;t++){
        double cx=x0+shift[2*t]+(n-1)*.5,cy=y0+shift[2*t+1]+(n-1)*.5;
        double pad=.5*(fabs(ct)+fabs(st));
        for(int y=0;y<n;y++)for(int x=0;x<n;x++){
            double u=ct*(x-cx)+st*(y-cy),v=ct*(y-cy)-st*(x-cx);
            if(fabs(v)>=b+pad||fabs(u)>=a+pad)continue;
            for(int j=0;j<slices;j++){
                double l=edges[j],r=edges[j+1];
                if(u<=l-pad||u>=r+pad)continue;
                int id=(t*slices+j)*N+y*n+x;
                if(v>=lo+pad&&v<=hi-pad&&u>=l+pad&&u<=r-pad&&pow((fabs(u)+pad)/a,2)+pow((fabs(v)+pad)/b,2)<=1){
                    rect[id]=ellipse[id]=1;continue;
                }
                Pt f[16],g[16];
                for(int i=0;i<4;i++){
                    double dx=(i==1||i==2)?.5:-.5,dy=i>=2?.5:-.5;
                    f[i]=(Pt){u+ct*dx+st*dy,v+ct*dy-st*dx};
                }
                int m=clip(f,4,g,0,l,1);
                m=clip(g,m,f,0,r,-1);m=clip(f,m,g,1,lo,1);m=clip(g,m,f,1,hi,-1);
                if(m<3)continue;
                double sr=0,se=0;
                for(int i=0;i<m;i++){
                    sr+=cross(f[i],f[(i+1)%m]);
                    g[i]=(Pt){f[i].x/a,f[i].y/b};
                }
                for(int i=0;i<m;i++)se+=diskedge(g[i],g[(i+1)%m]);
                rect[id]=sr*.5;ellipse[id]=se*.5*a*b;
            }
        }
    }
}

// Interpolated frequency-domain matched filtering on a fixed calibration reflector.
#include <cmath>
#include <vector>
extern "C" void scan(int n, int nt, int nr, int nf, int nfft,
 const double *points, const double *tx, const double *rx, const float *waves,
 const int *live, double f0, double df, double light, double *out) {
    const double cw=2*std::acos(-1.)*f0/light, scale=nfft*df/light;
    std::vector<double> rr(nr),cc(nr),ss(nr);
    for(int p=0;p<n;p++) {
        const double *q=points+3*p;
        auto dist=[&](const double *v){return std::sqrt((q[0]-v[0])*(q[0]-v[0])+(q[1]-v[1])*(q[1]-v[1])+(q[2]-v[2])*(q[2]-v[2]));};
        for(int j=0;j<nr;j++){rr[j]=dist(rx+3*j);cc[j]=std::cos(cw*rr[j]);ss[j]=std::sin(cw*rr[j]);}
        double re[2]={},im[2]={},en[2]={},cnt[2]={};
        for(int i=0;i<nt;i++){
            double rt=dist(tx+3*i),ct=std::cos(cw*rt),st=std::sin(cw*rt);
            double real=0,imag=0,power=0,number=0;
            for(int j=0;j<nr;j++){
                const int pair=i*nr+j;
                if(!live[pair])continue;
                double index=scale*(rt+rr[j]);int ix=int(index);
                double fr=index-ix;const float *s=waves+2*(pair*nfft+ix);
                double a=s[0]+fr*(s[2]-s[0]),b=s[1]+fr*(s[3]-s[1]);
                real+=a*cc[j]-b*ss[j];imag+=a*ss[j]+b*cc[j];power+=a*a+b*b;number++;
            }
            int group=i%2; re[group]+=ct*real-st*imag;im[group]+=ct*imag+st*real;
            en[group]+=power;cnt[group]+=number;
        }
        for(int split=0;split<3;split++){
            const bool both=split==0;int k=split==2?1:0;
            double a=both?re[0]+re[1]:re[k],b=both?im[0]+im[1]:im[k];
            double e=both?en[0]+en[1]:en[k],l=both?cnt[0]+cnt[1]:cnt[k];
            double mag=std::hypot(a,b)/l,cf=(a*a+b*b)/(l*e+1e-30);
            double *dest=out+p*9+split*3;dest[0]=mag;dest[1]=mag*(.25+.75*std::sqrt(cf));dest[2]=mag*cf;
        }
    }
}

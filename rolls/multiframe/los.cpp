// Geometric line of sight through a voxel grid. No measured-return filtering.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>

namespace {
struct Axis {
    int cell, step;
    double next, delta;
    Axis(double o, double d):cell(int(std::floor(o))),step((d>0)-(d<0)) {
        delta = d==0 ? std::numeric_limits<double>::infinity() : std::abs(1/d);
        next = d==0 ? delta : (cell + (d>0) - o)/d;
    }
    void advance(double t) {
        if(next <= t+1e-12) {cell+=step; next+=delta;}
    }
};
inline bool inside(const double *o,int i,int j) {
    double dx=i+.5-o[0],dy=j+.5-o[1];
    return o[5]<=-1 || dx*o[3]+dy*o[4]>=o[5]*std::hypot(dx,dy);
}
inline void trace(const uint8_t *occ,int ny,int nz,const double *o,int i,int j,int k,
                  uint8_t *mask,uint8_t bit) {
    Axis x(o[0],i+.5-o[0]), y(o[1],j+.5-o[1]), z(o[2],k+.5-o[2]);
    // Both endpoints lie in the grid. The target surface itself is visible.
    for(;;) {
        const int idx=(x.cell*ny+y.cell)*nz+z.cell;
        if(occ[idx]==255) return;
        mask[idx]|=bit;
        if(occ[idx]!=0 || (x.cell==i && y.cell==j && z.cell==k)) return;
        double t=std::min(x.next,std::min(y.next,z.next));
        x.advance(t);y.advance(t);z.advance(t);
    }

}
}
extern "C" int sight(const uint8_t *occ, int nx,int ny,int nz,int first,
                     const double *sensor,int n,uint8_t *mask) {
    for(int s=0;s<n;s++){
        const double *o=sensor+s*6;
        if(!(o[0]>=0 && o[0]<nx && o[1]>=0 && o[1]<ny && o[2]>=0 && o[2]<nz))return -1;
        for(int i=first;i<nx;i++) for(int j=0;j<ny;j++){
            if(!inside(o,i,j)) continue;
            for(int k=0;k<nz;k++)
                trace(occ,ny,nz,o,i,j,k,mask,uint8_t(1u<<s));
        }
        // Grazing rays may touch cells across the assumed FOV edge.
        for(int i=first;i<nx;i++) for(int j=0;j<ny;j++)
            if(!inside(o,i,j)) for(int k=0;k<nz;k++)
                mask[(i*ny+j)*nz+k]&=uint8_t(~(1u<<s));
    }
    return 0;
}

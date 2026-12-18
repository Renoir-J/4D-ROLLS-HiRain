// Optional CPU traversal for finite, measured rays. Compiled explicitly by the caller.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace {
struct Beam {
    int32_t x=0, y=0, z=0;
    double u[3], range=0;
};
constexpr double inf=std::numeric_limits<double>::infinity();
}
extern "C" void trace(const double* o, const double* points, int64_t n,
                      const double* lo, const int32_t* dims, double size,
                      double start, double margin, uint8_t* out) {
    size_t capacity=2;
    while (capacity < 2*(size_t)n) capacity*=2;
    std::vector<Beam> beams(capacity);
    std::vector<size_t> order;
    order.reserve(n);
    for (int64_t j=0; j<n; ++j) {
        double d[3];
        for (int k=0;k<3;++k) d[k]=points[3*j+k]-o[k];
        double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
        if (!(r>start+margin) || !std::isfinite(r)) continue;
        int32_t key[3];
        for (int k=0;k<3;++k) key[k]=int32_t(std::nearbyint(d[k]/r*1e8));
        size_t p=(uint32_t(key[0])*73856093u ^ uint32_t(key[1])*19349663u ^
                  uint32_t(key[2])*83492791u)&(capacity-1);
        while (beams[p].range && (beams[p].x!=key[0] || beams[p].y!=key[1] || beams[p].z!=key[2]))
            p=(p+1)&(capacity-1);
        auto &b=beams[p];
        if (!b.range) order.push_back(p);
        else if (r>=b.range) continue;
        b.x=key[0]; b.y=key[1]; b.z=key[2]; b.range=r;
        for (int k=0;k<3;++k) b.u[k]=d[k]/r;
    }
    for (size_t p:order) {
        const auto &b=beams[p];
        double a=start, end=b.range-margin;
        for (int k=0;k<3;++k) {
            double low=lo[k]-o[k], high=lo[k]+dims[k]*size-o[k];
            if (std::abs(b.u[k])<1e-13) {
                if (low>0 || high<=0) end=-1;
            } else {
                double u=low/b.u[k],v=high/b.u[k];
                a=std::max(a,std::min(u,v)); end=std::min(end,std::max(u,v));
            }
        }
        if (a+1e-10>=end) continue;
        int cell[3], step[3];
        double next[3];
        for (int k=0;k<3;++k) {
            cell[k]=std::clamp(int(std::floor((o[k]+b.u[k]*a-lo[k])/size)),0,dims[k]-1);
            step[k]=b.u[k]>0?1:-1;
            next[k]=std::abs(b.u[k])<1e-13?inf:
                (lo[k]+(cell[k]+(step[k]>0))*size-o[k])/b.u[k];
        }
        while (a+1e-10<end) {
            double t=std::min({next[0],next[1],next[2],end});
            if (t>a+1e-10) out[(cell[0]*dims[1]+cell[1])*dims[2]+cell[2]]=1;
            if (t>=end) break;
            bool outside=false;
            for (int k=0;k<3;++k) if (next[k]<=t+1e-10) {
                cell[k]+=step[k];
                if (cell[k]<0 || cell[k]>=dims[k]) { outside=true; break; }
                next[k]=(lo[k]+(cell[k]+(step[k]>0))*size-o[k])/b.u[k];
            }
            if (outside) break;
            a=std::max(a,t);
        }
    }
}

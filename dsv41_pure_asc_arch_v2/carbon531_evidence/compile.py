from pathlib import Path
import os,shlex,subprocess,concurrent.futures
root=Path(os.environ['O'])
flags=shlex.split((Path(os.environ["SWF"])/"build.log").read_text().splitlines()[0].split(" -dc ")[0])
cases={
'empty': 'static_assert(__cplusplus >= 201703L);',
'cpp20': '''static_assert(__cplusplus >= 202002L);
consteval int f(){return 20;}
enum class K{a}; using enum K;
struct B{int i;}; template<B x> struct T { static constexpr int n=x.i; };
static_assert(T<B{f()}>::n==20); static_assert([]<class X>(X x){return x+1;}(long{3})==4);''',
'bit':'#include <bit>\nstatic_assert(std::countr_zero(8u)==3);',
'flow':'#include "decode.hpp"\nstatic_assert(decode::layer.status()==flow::Error::ok);',
'hint':'#include <pto/pto-inst.hpp>\nstatic_assert((int)pto::TLoadL2Hint::NotAllocKeep==4);'
}
end='\nextern "C" __global__ __aicore__ void probe(__gm__ unsigned* x){x[0]=__cplusplus;}\n'
def go(case):
 n,std=case
 fname=n+std
 (root/(fname+'.cpp')).write_text(cases[n]+end)
 cmd=['-std=c++'+std if f.startswith('-std=') else f for f in flags]+['-I'+os.environ['V']+'/include','-dc',fname+'.cpp','-o',fname+'.o']
 p=subprocess.run(cmd,capture_output=True,text=True)
 log=p.stdout+p.stderr
 (root/(fname+'.log')).write_text(shlex.join(cmd)+'\n'+log)
 print(fname,p.returncode,';'.join(x[:163] for x in log.splitlines() if 'error:' in x)[:290])
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:list(ex.map(go,[(n,s) for n in cases for s in ('17','20')]))

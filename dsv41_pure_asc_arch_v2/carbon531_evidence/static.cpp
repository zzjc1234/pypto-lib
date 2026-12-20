#include "decode.hpp"
using namespace decode;
using enum Team;
enum P{K,A,B,O,Z,count};
static_assert([]{Program<P,Team> g;auto r=g.ring(Pool::UB,512,1);
 g.publish(attn,K,pull,{},r[0]);g.publish(attn,A,vec,{K});
 g.publish(attn,B,from_ub,{A});g.publish(attn,O,pull,{B},r[1]);g.publish(attn,Z,vec,{O});
 return g.status()==Error::ok&&g.signal(A,O).kind==Kind::covered;}());
static_assert([]{Program<P,Team> g;g.publish(attn,K,vec,{});g.publish(attn,A,{Core::V1,Pipe::V},{K});return g.status()==Error::endpoint;}());
static_assert([]{Program<P,Team> g;auto r=g.ring(Pool::UB,129*KiB,1);auto r1=g.ring(Pool::UB,129*KiB,1);g.publish(attn,K,{Core::V0,Pipe::V},{},r[0]);g.publish(attn,A,{Core::V1,Pipe::V},{},r1[0]);return g.status()==Error::capacity;}());
static_assert([]{Program<P,Team> g;auto r=g.ring(Pool::L1,32768,1);g.publish(attn,K,load,{},r[0]);g.publish(attn,A,read,{K});auto t=r[1];t.bytes=16384;g.publish(attn,B,load,{},t);return g.status()==Error::alias;}());
static_assert([]{Program<P,Team> g; auto r=g.ring(Pool::UB,512,1);
 g.publish(attn,K,pull,{},r[0]);g.publish(attn,A,vec,{K});g.publish(attn,B,store,{A,K});
 g.publish(attn,O,pull,{},r[1]);g.publish(attn,Z,vec,{O});
 return g.status()==Error::ok&&g.signal(A,O).kind==Kind::event&&g.signal(B,O).kind==Kind::event;}());

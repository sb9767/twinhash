#include <stdint.h>
#include <time.h>
#include <stdlib.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  double dur=atof(argv[1]); volatile uint64_t flag=0; uint64_t seen=0; double end=now()+dur;
  /* busy-poll a flag like the host thread of the GPU->host lookup path */
  while(1){ for(int i=0;i<100000;i++){ if(flag!=seen){seen=flag;} } if(now()>end) break; }
  return (int)seen;
}

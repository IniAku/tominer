tominer (iniaku build)
======================

PearlHash (PRL) GPU miner for NVIDIA (RTX 20 series and newer) and AMD (RX 6000 series and newer),
built from IniAku/tominer branch "iniaku" = upstream tomprl/tominer + one small patch:

  TOMINER_PAUSE_COOLDOWN_MS  overrides the 10 s cooldown of POST /control/pause and /control/resume.
                             iniaku-miner sets it to 0: it hands the GPU to Epic Cash ProgPoW/Cuckoo
                             on their block turns and back to Pearl in between.

The CUDA and HIP kernels are embedded in the binary (self-contained build), no .prlkb files needed.
0% dev fee. MIT licence (see LICENSE), original work by Tom Pearl.

Standalone example (our pool, SSL):
  tominer -o stratum+ssl://stratum-prl.iniaku.my.id:3361 -u YOUR_PRL_ADDRESS -w rig1

Inside iniaku-miner you only set "pearl-wallet" in iniaku-miner.json; the launcher starts tominer.
Pool and stats: https://pearl.iniaku.my.id

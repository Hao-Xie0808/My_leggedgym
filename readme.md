# DreamWaQ+AMP

#### Isaacgym 安装

```bash
pip install -e ~/isaacgym/python
```
#### rsl 
```bash
pip install -e ./rsl_rl
```
#### legged_gym
```bash
pip install -e .
```

```bash
    python legged_gym/scripts/train.py --task=go2_cts --headless
```  

```bash
    python legged_gym/scripts/play_cts.py --task=go2_cts
```  

```bash
    python legged_gym/scripts/train.py --task=go2_amp_cts --headless
```  

```bash
    python legged_gym/scripts/play_amp_cts.py --task=go2_amp_cts
```  
```bash
    python legged_gym/scripts/replay_amp_data.py --task=go2_amp_cts
```
## TODO
- [ ] fix code
- [ ] add go2
- [ ] add g1
- [ ] sim2real


## Code reference: 

**[Dreamwaq](https://github.com/Manaro-Alpha/DreamWaQ)**

**[Himloco](https://github.com/InternRobotics/HIMLoco)**

**[genesis_lr](https://github.com/lupinjia/genesis_lr)**

**[rl_amp](https://github.com/fan-ziqi/rl_amp)**

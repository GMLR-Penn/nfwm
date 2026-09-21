# Third-party notices

The LeWM and SMWM snapshots retain their respective upstream MIT licenses in
`models/lewm/LICENSE` and `models/smwm/LICENSE`.
The baseline modules in `world_models/lewm_*.py` and
`world_models/smwm_*.py` derive from those same upstream projects and are
covered by the corresponding retained notices. Shared baseline transformer
code is kept in `world_models/lewm_module.py`.

Flow and attention code in `world_models/flow.py` and its NFWM integration
derive from the existing NFWM implementation. Its retained MIT notice is in
`nfwm/LICENSE`.

The ordinary Atari reset protocol in `boxing/envs/__init__.py` follows the
NoopResetEnv/FireResetEnv wrappers distributed with CleanRL and Stable Baselines.
It retains the corresponding MIT notice below. This repository does not include
CleanRL's PPO training or data-collection pipeline.

Upstream: [CleanRL license](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/LICENSE).

MIT License

Copyright (c) 2019 CleanRL developers

Copyright (c) 2019 Antonin Raffin

Copyright (c) 2020 Stable-Baselines Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

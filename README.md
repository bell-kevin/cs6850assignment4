<a name="readme-top"></a>

# 
kb24850@morpheus:~/cs6850-sum25$ g++ -O3 -std=c++23 -mavx512f -o iLpmmm.x iLpmmm.cpp -lfmt

kb24850@morpheus:~/cs6850-sum25$ ./iLpmmm.x

Table of Results

Implementation       Flags             Time (s)  Speedup

Baseline (scalar)    -O3 -mavx512f       38.563     1.0x

ILP=2                -O3 -mavx512f       21.077     1.8x

ILP=4                -O3 -mavx512f       12.768     3.0x

ILP=8                -O3 -mavx512f        9.895     3.9x

ILP=16               -O3 -mavx512f        7.863     4.9x

AVX-512              -O3 -mavx512f        2.339    16.5x

AVX-512 ILP=4        -O3 -mavx512f        1.468    26.3x

kb24850@morpheus:~/cs6850-sum25$ 

--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Souce Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bellKevin.me) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

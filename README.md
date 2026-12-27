# DAIN (Depth-Aware Video Frame Interpolation)
[Project](https://sites.google.com/view/wenbobao/dain) **|** [Paper](http://arxiv.org/abs/1904.00830)

[Wenbo Bao](https://sites.google.com/view/wenbobao/home),
[Wei-Sheng Lai](http://graduatestudents.ucmerced.edu/wlai24/), 
[Chao Ma](https://sites.google.com/site/chaoma99/),
Xiaoyun Zhang, 
Zhiyong Gao, 
and [Ming-Hsuan Yang](http://faculty.ucmerced.edu/mhyang/)

IEEE Conference on Computer Vision and Pattern Recognition, Long Beach, CVPR 2019

This work is developed based on our TPAMI work [MEMC-Net](https://github.com/baowenbo/MEMC-Net), where we propose the adaptive warping layer. Please also consider referring to it.

### Table of Contents
1. [Introduction](#introduction)
1. [Citation](#citation)
1. [Requirements and Dependencies](#requirements-and-dependencies)
1. [Installation](#installation)
1. [Testing Pre-trained Models](#testing-pre-trained-models)
1. [Downloading Results](#downloading-results)
1. [Slow-motion Generation](#slow-motion-generation)
1. [Training New Models](#training-new-models)
1. [Google Colab Demo](#google-colab-demo)

### Introduction
We propose the **D**epth-**A**ware video frame **IN**terpolation (**DAIN**) model to explicitly detect the occlusion by exploring the depth cue.
We develop a depth-aware flow projection layer to synthesize intermediate flows that preferably sample closer objects than farther ones.
Our method achieves state-of-the-art performance on the Middlebury dataset. 
We provide videos [here](https://www.youtube.com/watch?v=-f8f0igQi5I&t=5s).

<!--![teaser](http://vllab.ucmerced.edu/wlai24/LapSRN/images/emma_text.gif)-->

<!--[![teaser](https://img.youtube.com/vi/icJ0WbPsE20/0.jpg)](https://www.youtube.com/watch?v=icJ0WbPsE20&feature=youtu.be)
<!--<iframe width="560" height="315" src="https://www.youtube.com/embed/icJ0WbPsE20" frameborder="0" allow="accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
![teaser](http://vllab1.ucmerced.edu/~wenbobao/DAIN/kart-turn_compare.gif)


<!--哈哈我是注释，不会在浏览器中显示。
Beanbags
https://drive.google.com/open?id=170vdxANGoNKO5_8MYOuiDvoIXzucv7HW
Dimentrodon
https://drive.google.com/open?id=14n7xvb9hjTKqfcr7ZpEFyfMvx6E8NhD_
DogDance
https://drive.google.com/open?id=1YWAyAJ3T48fMFv2K8j8wIVcmQm39cRof
Grove2
https://drive.google.com/open?id=1sJLwdQdL6JYXSQo_Bev0aQMleWacxCsN
Grove3
https://drive.google.com/open?id=1jGj3UdGppoJO02Of8ZaNXqDH4fnXuQ8O
Hydrangea
https://drive.google.com/open?id=1_4kVlhvrmCv54aXi7vZMk3-FtRQF7s0s
MiniCooper
https://drive.google.com/open?id=1pWHtyBSZsOTC7NTVdHTrv1W-dxa95BLo
RubberWhale
https://drive.google.com/open?id=1korbXsGpSgJn7THBHkLRVrJMtCt5YZPB
Urban2
https://drive.google.com/open?id=1v57RMm9x5vM36mCgPy5hresXDZWtw3Vs
Urban3
https://drive.google.com/open?id=1LMwSU0PrG4_GaDjWRI2v9hvWpYwzRKca
Venus
https://drive.google.com/open?id=1piPnEexuHaiAr4ZzWSAxGi1u1Xo_6vPp
Walking
https://drive.google.com/open?id=1CgCLmVC_WTVTAcA_IdWbLqR8MS18zHoa
-->

<p float="middle">
<img src="docs/teaser/DogDance.jpg" width="200"/>
<img src="docs/teaser/Walking.jpg" width="200"/>
<img src="docs/teaser/MiniCooper.jpg" width="200"/>
<img src="docs/teaser/Beanbags.jpg" width="200"/>
</p>

<p float="middle">
<img src="docs/teaser/Grove2.jpg" width="200"/>
<img src="docs/teaser/Grove3.jpg" width="200"/>
<img src="docs/teaser/Urban2.jpg" width="200"/>
<img src="docs/teaser/Urban3.jpg" width="200"/>
</p>

<p float="middle">
<img src="docs/teaser/Venus.jpg" width="200"/>
<img src="docs/teaser/RubberWhale.jpg" width="200"/>
<img src="docs/teaser/Hydrangea.jpg" width="200"/>
<img src="docs/teaser/Dimentrodon.jpg" width="200"/>
</p>

### Citation
If you find the code and datasets useful in your research, please cite:

    @inproceedings{DAIN,
        author    = {Bao, Wenbo and Lai, Wei-Sheng and Ma, Chao and Zhang, Xiaoyun and Gao, Zhiyong and Yang, Ming-Hsuan}, 
        title     = {Depth-Aware Video Frame Interpolation}, 
        booktitle = {IEEE Conference on Computer Vision and Pattern Recognition},
        year      = {2019}
    }
    @article{MEMC-Net,
         title={MEMC-Net: Motion Estimation and Motion Compensation Driven Neural Network for Video Interpolation and Enhancement},
         author={Bao, Wenbo and Lai, Wei-Sheng, and Zhang, Xiaoyun and Gao, Zhiyong and Yang, Ming-Hsuan},
         journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
         doi={10.1109/TPAMI.2019.2941941},
         year={2018}
    }

### Requirements and Dependencies
- Ubuntu (We test with Ubuntu = 16.04.5 LTS)
- Python (We test with Python = 3.6.8 in Anaconda3 = 4.1.1)
- Cuda & Cudnn (We test with Cuda = 9.0 and Cudnn = 7.0)
- PyTorch (The customized depth-aware flow projection and other layers require ATen API in PyTorch = 1.0.0)
- GCC (Compiling PyTorch 1.0.0 extension files (.c/.cu) requires gcc = 4.9.1 and nvcc = 9.0 compilers)
- NVIDIA GPU (We use Titan X (Pascal) with compute = 6.1. `my_package/compiler_args.py` emits every listed GPU arch that the installed `nvcc` supports, and also adds the current GPU arch when CUDA is available.)
- Python packages listed in `requirements.txt`

The original research environment is still the reference setup. Newer PyTorch / CUDA stacks may need extra compiler flags, but the Python utilities in this branch no longer depend on removed APIs such as `scipy.misc.imread`. `compiler_args.py` selects the C++ dialect from the installed `ATen/ATen.h` guard when that header names one, and otherwise uses `-std=c++11` for PyTorch 1.0-1.4, `-std=c++14` for PyTorch 1.5-2.0, `-std=c++17` for PyTorch 2.1-2.13, and `-std=c++20` for PyTorch 2.14 or newer. PyTorch 2.14 headers reject C++17. `nvcc` accepts `-std=c++20` starting with CUDA 12, so a PyTorch 2.14 extension build needs a CUDA 12 toolkit.

### Installation
This repository is the DAIN research code. It is not DAIN-App.

Download repository:

    $ git clone https://github.com/baowenbo/DAIN.git
    $ cd DAIN
    $ pip install -r requirements.txt

You also need a CUDA toolkit whose `nvcc` matches the PyTorch CUDA build, plus a working NVIDIA driver. If compilation cannot find CUDA, set `CUDA_HOME`, for example `export CUDA_HOME=/usr/local/cuda`.

Both `build.sh` scripts check the toolkit before compiling. CUDA 10.1 and later expect `$CUDA_HOME/include/crt/host_defines.h`. If that file is missing, reinstall the CUDA development headers for the same toolkit version reported by `torch.version.cuda`. Copying `host_defines.h` into a new `crt/` directory makes that include recurse and does not fix the build. The check looks for PyTorch CUDA headers under both `torch/include` and the older `torch/lib/include` layout, and it requires `c10/cuda/impl/cuda_cmake_macros.h` only when the installed headers include that file. On Linux, set `CC` to choose the host compiler for both the `nvcc` probe and CUDA extension builds. With `CC` unset, both use the host compiler selected by `nvcc`. The compiler also needs a GCC release supported by that CUDA version: CUDA 10.1 supports GCC 8, and CUDA 11.8 supports GCC 11. If the error is `c10/cuda/impl/cuda_cmake_macros.h: No such file or directory`, reinstall PyTorch in the current environment; headers from `/usr/include/c10` belong to a different libtorch and cannot be mixed in.

Before building Pytorch extensions, be sure you have `pytorch >= 1.0.0` in the **current** Python environment:
    
    $ python -c "import torch; print(torch.__version__, torch.version.cuda)"
    
Generate our PyTorch extensions. The build scripts use the active `python`, and no longer require a conda env named `pytorch1.0.0`:
    
    $ cd my_package 
    $ ./build.sh

Generate the Correlation package required by [PWCNet](https://github.com/NVlabs/PWC-Net/tree/master/PyTorch/external_packages/correlation-pytorch-master):
    
    $ cd ../PWCNet/correlation_package_pytorch1_0
    $ ./build.sh
    $ cd ../../

If demo or training later reports `No module named 'filterinterpolation_cuda'` or another `*_cuda` module, the extension build did not finish. Re-run both `build.sh` scripts in the same Python environment that will run the demo.


### Testing Pre-trained Models
Make model weights dir and Middlebury dataset dir:

    $ cd DAIN
    $ mkdir model_weights
    $ mkdir MiddleBurySet
    
Download pretrained models. The original UC Merced URLs are no longer available. Use the helper script, which fetches `best.pth` from the author's Google Drive and falls back to a HuggingFace mirror if Drive is unreachable. The script also checks SHA256 hashes and the official file sizes, because a truncated or HTML error download can make Middlebury results look black. A wrong-size file is replaced. If `model_weights/best.pth` has the official size but a different hash, the script leaves that file in place and exits with an error instead of reporting the weights as ready:

    $ bash download_pretrained.sh

`best.pth` can also be downloaded manually:

    $ mkdir -p model_weights
    $ wget -O model_weights/best.pth "https://drive.google.com/uc?export=download&id=1HNbL8oMF3LUn-RHpZYKgTUFQy9EGXkH2"
    $ wget -O model_weights/best.pth "https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/best.pth"

and Middlebury dataset:
    
    $ cd MiddleBurySet
    $ wget https://vision.middlebury.edu/flow/data/comp/zip/other-color-allframes.zip
    $ unzip other-color-allframes.zip
    $ wget https://vision.middlebury.edu/flow/data/comp/zip/other-gt-interp.zip
    $ unzip other-gt-interp.zip
    $ cd ..

If the CUDA extensions are not built yet:

    $ cd my_package && sh build.sh && cd ..
    $ cd PWCNet/correlation_package_pytorch1_0 && sh build.sh && cd ../..

We are good to go by:

    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury.py

The interpolated results are under `MiddleBurySet/other-result-author/[random number]/`, where the `random number` is used to distinguish different runnings.

`demo_MiddleBury.py` evaluates the Middlebury **OTHER** set and prints interpolation error (IE), PSNR, and SSIM against the ground-truth middle frame. IE is the mean absolute RGB error used by the Middlebury interpolation benchmark; papers also call this NIE. SSIM is computed with `skimage.metrics.structural_similarity`. In the CVPR 2019 paper, Table 1 / Table 4 report OTHER-set IE around 2.04. The EVALUATION set is a different split; Table 3 reports DAIN average IE 4.86 there. An OTHER-set demo average near 4.5 usually means the wrong weights, a different subset, or a failed interpolation, not the published OTHER-set number.

PWC-Net warping now calls `grid_sample(..., align_corners=True)`. That matches the PyTorch 1.0 behavior used to train the released weights. Newer PyTorch defaults `align_corners` to `False`, which shifts the sampling grid and can make interpolated frames drift or shake, especially near the borders. PyTorch 1.0 does not accept the `align_corners` keyword, so the warp falls back to the old call on that version.

### Downloading Results
Our DAIN model achieves the state-of-the-art performance on the UCF101, Vimeo90K, and Middlebury ([*eval*](https://vision.middlebury.edu/flow/eval/results/results-n1.php) and *other*).
Download our interpolated results with:
    
The original result archives were hosted on `vllab1.ucmerced.edu`, which is no longer available. Re-run the demo scripts to regenerate Middlebury interpolations.
    
    
### Slow-motion Generation
Our model is fully capable of generating slow-motion effect with minor modification on the network architecture.
Run the following code by specifying `time_step = 0.25` to generate x4 slow-motion effect:

    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury_slowmotion.py --netName DAIN_slowmotion --time_step 0.25

or set `time_step` to `0.125` or `0.1` as follows 

    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury_slowmotion.py --netName DAIN_slowmotion --time_step 0.125
    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury_slowmotion.py --netName DAIN_slowmotion --time_step 0.1
to generate x8 and x10 slow-motion respectively. Or if you would like to have x100 slow-motion for a little fun.
    
    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury_slowmotion.py --netName DAIN_slowmotion --time_step 0.01

You may also want to create gif animations by:
    
    $ cd MiddleBurySet/other-result-author/[random number]/Beanbags
    $ convert -delay 1 *.png -loop 0 Beanbags.gif //1*10ms delay 

Have fun and enjoy yourself!

The Colab notebook can interpolate only a frame range with `START_FRAME` and `END_FRAME`. Frame numbers start at 1. `SCENE_SPLIT` holds the nearer source frame across a detected cut instead of interpolating between unrelated shots. The same check is available as `--scene_threshold` in `colab_interpolate.py`; `0` disables it. The threshold is measured on an 8-bit scale, including 16-bit PNG input. `SEAMLESS` still interpolates the wraparound pair from the last frame back to the first frame. `FRAME_MIXER=claymation` is for animation that holds each drawing for two frames: at 2x it detects those near-duplicate frames and interpolates across the hold so the motion does not pause and then jump. Use `--mixer claymation` for 2× interpolation. The mixer treats near-2× ratios such as 23.976→48 and 29.97→60 as exactly one midpoint per frame pair.

For a CUDA out-of-memory error in Colab, set `TILE_SIZE` to 768 (CLI: `--tile_size 768`) and reduce it further if necessary. Each tile uses surrounding pixels for context, but motion across tile boundaries can differ from whole-frame interpolation. The default is whole-frame inference with cuDNN autotuning disabled to limit workspace memory. Pass `--cudnn_benchmark` to opt into autotuning.

MegaDepth predicts log-depth. DAIN converts it to inverse depth with `1e-6 + 1 / exp(log_depth)` before `DepthFlowProjectionModule`, so the projection layer receives positive depth weights. Optical flow comes from `flownets`; log-depth comes from `depthNet`.

The residual rectify blocks use `3x3` convolutions. Figure 4(b) in the paper drawing a `7x7` kernel is a figure error.

### Training New Models
Download the Vimeo90K triplet dataset for video frame interpolation task, also see [here](https://github.com/anchen1011/toflow/blob/master/download_dataset.sh) by [Xue et al., IJCV19](https://arxiv.org/abs/1711.09078).
    
    $ cd DAIN
    $ mkdir /path/to/your/dataset & cd /path/to/your/dataset 
    $ wget http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip
    $ unzip vimeo_triplet.zip
    $ rm vimeo_triplet.zip

Download the pretrained MegaDepth and PWCNet models. `download_pretrained.sh` fetches these as well. Manual download:
    
    $ mkdir -p MegaDepth/checkpoints/test_local
    $ wget -O MegaDepth/checkpoints/test_local/best_generalization_net_G.pth https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/best_generalization_net_G.pth
    $ wget -O PWCNet/pwc_net.pth.tar https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/pwc_net.pth.tar
    
Run the training script:

    $ CUDA_VISIBLE_DEVICES=0 python train.py --datasetPath /path/to/your/dataset --batch_size 1 --save_which 1 --lr 0.0005 --rectify_lr 0.0005 --flow_lr_coe 0.01 --occ_lr_coe 0.0 --filter_lr_coe 1.0 --ctx_lr_coe 1.0 --alpha 0.0 1.0 --patience 4 --factor 0.2
    
The optimized models will be saved to the `model_weights/[random number]` directory, where [random number] is generated for different runs.

A custom dataset can reuse the Vimeo90K layout: each sample is a folder with `im1.png`, `im2.png`, and `im3.png`, listed in `tri_trainlist.txt` and `tri_testlist.txt`. The loader currently crops `256x448` patches, so HD frames should be cropped or resized to at least that size before training. Grayscale frames are converted to RGB by `dain_io.imread`.

The PWC-Net warp grid used to be limited to batch size 3 and `1024x2048`. The warp now grows that cached grid when a larger batch or padded frame is used.

The training and demo scripts now pass frames as `(batch, frames, C, H, W)`, so `nn.DataParallel` can split the batch dimension. The networks still accept the legacy `(frames, batch, C, H, W)` layout when the batch size is not equal to the frame count. Unpacked frames are copied into dense storage before the CUDA layers run. On recent PyTorch, a batch-size-1 slice can still look contiguous while keeping the stacked-frame stride, and the CUDA kernels then skip the write and return nearly black frames. The custom `my_package` layers only ship CUDA kernels; CPU tensors raise a clear error instead of calling missing `*_cpu_forward` symbols.

Replace the pre-trained `model_weights/best.pth` model with the newly trained `model_weights/[random number]/best.pth` model.
Then test the new model by executing: 

    $ CUDA_VISIBLE_DEVICES=0 python demo_MiddleBury.py

### Google Colab Demo
This is a modification of DAIN that allows the usage of Google Colab and is able to do a full demo interpolation from a source video to a target video.

Original Notebook File by btahir can be found [here](https://github.com/baowenbo/DAIN/issues/44).

To use the Colab, follow these steps:

- Open this link: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baowenbo/DAIN/blob/master/Colab_DAIN.ipynb)
- Or download the `Colab_DAIN.ipynb` file ([link](https://raw.githubusercontent.com/baowenbo/DAIN/master/Colab_DAIN.ipynb)), visit Google Colaboratory ([link](https://colab.research.google.com/)), and upload the notebook.
- Start running the cells one by one, following the instructions.

Colab file authors: [Styler00Dollar](https://github.com/styler00dollar) and [Alpha](https://github.com/AlphaGit).

### Contact
[Wenbo Bao](mailto:bwb0813@gmail.com); [Wei-Sheng (Jason) Lai](mailto:phoenix104104@gmail.com)

### License
See [MIT License](https://github.com/baowenbo/DAIN/blob/master/LICENSE)

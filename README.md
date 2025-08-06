# Introduction
This is the official implementation of DTM-V.

# Installation

Download detectron2 and compressAI from the following link,then put them under `./packages/Environment/`.  
- detectron2  
https://codeload.github.com/facebookresearch/detectron2/zip/refs/tags/v0.5   
- compressAI  
https://codeload.github.com/InterDigitalInc/CompressAI/zip/refs/heads/master  

Download detectron2 Model from the following link,then put it under `./packages/Model/Detector_model/`.  
- model_final_68b088.pkl  
https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x/139173657/model_final_68b088.pkl

To install the DTM-V package (python=3.8), run

```
bash install.sh
```

# Usage
- To encode images
```
CUDA_VISIBLE_DEVICES=1 python ./tools/main.py 
  --mode compress 
  --input-files-dir <image_file_dir> 
  --byte-stream-dir <bitstream_file_dir> 
  --quality <0~31> 
  --rec_img true 
  --rec_image_format sRGB 
  --save <log_file_save_dir> 
```
- To decode bitstreams
```
CUDA_VISIBLE_DEVICES=1 python ./tools/main.py 
  --mode decompress 
  --byte-stream-dir <bitstream_file_dir> 
  --output-files-dir <rec_feature_dir> 
  --rec-imgs-dir <rec-imgs-dir> 
  --save <log_file_save_dir>
  ```
- To inference by reconstructing features
```
cd ./scripts/Feature_inference_scripts
bash inference_task.sh
```

# Tools
- Rate Control Tool
  - This tool only works on encoder and is used to achieve image level rate control.  
  - This tool is turned off by default. To enable it, please add the following command to the encoder, where <target_bit> needs to be modified to the target rate value (bit).
    ```
      --rate_control_flag
      --rate_control_target_bit <target_bit> 
    ```

# Encoding/decoding DCM test dataset  
The scripts to encode/decode the DCM test dataset are in folder `./scripts/DCM_Datasets_Scripts`.    

# Release information
- Version 1.1
  - Incorporate proposal DCM-I-148, DCM-I-149 and DCM-I-150 technologies into the reference software;
  - Various bug fixes and improvements;
- Version 1.0
  - Incorporate proposal DCM-I-122, DCM-I-123 and DCM-I-124 technologies into the reference software;
  - Adjust the syntax structure of the bitstream;  
  - Various bug fixes and improvements;  
- Version 0.4  
  - Incorporate proposal DCM-I-110 and DCM-I-118 technologies into the reference software;  
  - Optimize the inference process of reference software;   
- Version 0.3  
  - Incorporate proposal DCM-I-116 technologies into the reference software;   
- Version 0.2.1  
  - Adjust the syntax structure of the bitstream;  
- Version 0.2 
  - Add image pre-processing scaling interface and feature adapter interface;  
- Version 0.1 
  - The initial version of the DTM-V common framework (DCM reference software);   


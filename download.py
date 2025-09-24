# download_models.py
from modelscope.hub.snapshot_download import snapshot_download

# # 下载流式ASR模型
# print("正在下载流式ASR模型...")
# asr_model_dir = snapshot_download('iic/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online', 
#                                  cache_dir='./models')

# # 下载实时标点模型
# print("正在下载实时标点模型...")
# punc_model_dir = snapshot_download('iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', 
#                                   cache_dir='./models')

# vad_model_dir = snapshot_download('iic/speech_fsmn_vad_zh-cn-16k-common-pytorch')
# print("正在下载实时标点模型...")
spk_model_dir = snapshot_download('iic/speech_campplus_sv_zh-cn_16k-common', 
                                  cache_dir='./models',
                                  revision='v2.0.2')  # 指定版本


# print(f"ASR模型下载到: {asr_model_dir}")
# print(f"标点模型下载到: {punc_model_dir}")
# print(f"VAD模型下载到: {asr_model_dir}")
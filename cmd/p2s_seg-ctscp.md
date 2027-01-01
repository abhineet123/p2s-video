<!-- MarkdownTOC -->

- [train](#train_)
    - [p-1024-sub-8-lac-fbb       @ train](#p_1024_sub_8_lac_fbb___trai_n_)
    - [p-1024-sub-4-lac-bac-fbb       @ train](#p_1024_sub_4_lac_bac_fbb___trai_n_)
    - [p-1024-res-640-sub-4-lac-bac-fbb       @ train](#p_1024_res_640_sub_4_lac_bac_fbb___trai_n_)
        - [on-val-put       @ p-1024-res-640-sub-4-lac-bac-fbb/train](#on_val_put___p_1024_res_640_sub_4_lac_bac_fbb_train_)
    - [p-1024-res-640-sub-4-lac-bac-fbb-vit-b       @ train](#p_1024_res_640_sub_4_lac_bac_fbb_vit_b___trai_n_)
        - [on-val-put       @ p-1024-res-640-sub-4-lac-bac-fbb-vit-b/train](#on_val_put___p_1024_res_640_sub_4_lac_bac_fbb_vit_b_train_)
    - [p-1024-res-640-sub-4-lac-bac-vit-b       @ train](#p_1024_res_640_sub_4_lac_bac_vit_b___trai_n_)
    - [p-1024-sub-4-lac-bac-c4       @ train](#p_1024_sub_4_lac_bac_c4___trai_n_)
    - [p-1024-sub-4-lac-bac-c4-fbb       @ train](#p_1024_sub_4_lac_bac_c4_fbb___trai_n_)
    - [p-1024-sub-4-lac-bac       @ train](#p_1024_sub_4_lac_bac___trai_n_)
    - [p-1024-sub-4-lac-bac-fbb       @ train](#p_1024_sub_4_lac_bac_fbb___trai_n__1)
    - [p-512-res-640-sub-4-lac-fbb-vit_b       @ train](#p_512_res_640_sub_4_lac_fbb_vit_b___trai_n_)
        - [on-val-put       @ p-512-res-640-sub-4-lac-fbb-vit_b/train](#on_val_put___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_)
        - [on-test       @ p-512-res-640-sub-4-lac-fbb-vit_b/train](#on_test___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_)
        - [on-val       @ p-512-res-640-sub-4-lac-fbb-vit_b/train](#on_val___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_)
            - [grs       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train](#grs___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_)
            - [d3       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train](#d3___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_)
            - [e5g       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train](#e5g___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_)
            - [z170       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train](#z170___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_)
    - [r-640-sub-8-dm2-fbb       @ train](#r_640_sub_8_dm2_fbb___trai_n_)
        - [on-val-put       @ r-640-sub-8-dm2-fbb/train](#on_val_put___r_640_sub_8_dm2_fbb_trai_n_)
        - [on-val       @ r-640-sub-8-dm2-fbb/train](#on_val___r_640_sub_8_dm2_fbb_trai_n_)
        - [on-train       @ r-640-sub-8-dm2-fbb/train](#on_train___r_640_sub_8_dm2_fbb_trai_n_)
    - [r-640-sub-8-lac-fbb       @ train](#r_640_sub_8_lac_fbb___trai_n_)
        - [8470p_put       @ r-640-sub-8-lac-fbb/train](#8470p_put___r_640_sub_8_lac_fbb_trai_n_)
        - [on-val       @ r-640-sub-8-lac-fbb/train](#on_val___r_640_sub_8_lac_fbb_trai_n_)
        - [on-train       @ r-640-sub-8-lac-fbb/train](#on_train___r_640_sub_8_lac_fbb_trai_n_)
    - [r-1280_640-p-640-sub-8-lac       @ train](#r_1280_640_p_640_sub_8_lac___trai_n_)
    - [r-1280_640-p-640-sub-8-lac-fbb-b10       @ train](#r_1280_640_p_640_sub_8_lac_fbb_b10___trai_n_)
        - [on-val       @ r-1280_640-p-640-sub-8-lac-fbb-b10/train](#on_val___r_1280_640_p_640_sub_8_lac_fbb_b10_train_)
    - [r-1280_640-p-640-sub-8-lac-fbb-b20       @ train](#r_1280_640_p_640_sub_8_lac_fbb_b20___trai_n_)
        - [on-val       @ r-1280_640-p-640-sub-8-lac-fbb-b20/train](#on_val___r_1280_640_p_640_sub_8_lac_fbb_b20_train_)
    - [r-1280_640-p-640-sub-8-lac-fbb       @ train](#r_1280_640_p_640_sub_8_lac_fbb___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-8-lac-fbb/train](#on_val_put___r_1280_640_p_640_sub_8_lac_fbb_train_)
        - [on-val       @ r-1280_640-p-640-sub-8-lac-fbb/train](#on_val___r_1280_640_p_640_sub_8_lac_fbb_train_)
        - [on-train       @ r-1280_640-p-640-sub-8-lac-fbb/train](#on_train___r_1280_640_p_640_sub_8_lac_fbb_train_)
        - [on-test       @ r-1280_640-p-640-sub-8-lac-fbb/train](#on_test___r_1280_640_p_640_sub_8_lac_fbb_train_)
            - [iter-129574       @ on-test/r-1280_640-p-640-sub-8-lac-fbb/train](#iter_129574___on_test_r_1280_640_p_640_sub_8_lac_fbb_train_)
    - [r-1280_640-p-640-sub-8-lac-fbb-c4       @ train](#r_1280_640_p_640_sub_8_lac_fbb_c4___trai_n_)
    - [r-1280_640-p-640-sub-8-lac-fbb-vit_b       @ train](#r_1280_640_p_640_sub_8_lac_fbb_vit_b___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train](#on_val_put___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_)
        - [on-val       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train](#on_val___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_)
        - [on-test       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train](#on_test___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_)
            - [43524       @ on-test/r-1280_640-p-640-sub-8-lac-fbb-vit_b/train](#43524___on_test_r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_)
    - [r-1280_640-p-640-sub-5-lac-fbb-vit_b       @ train](#r_1280_640_p_640_sub_5_lac_fbb_vit_b___trai_n_)
    - [r-1280_640-p-640-sub-4-lac-fbb-vit_b       @ train](#r_1280_640_p_640_sub_4_lac_fbb_vit_b___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train](#on_val_put___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_)
        - [on-val       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train](#on_val___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_)
        - [on-test       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train](#on_test___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_)
    - [r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b       @ train](#r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train](#on_val_put___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_)
        - [on-val       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train](#on_val___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_)
        - [on-train-0_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train](#on_train_0_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_)
        - [on-train-20_39       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train](#on_train_20_39___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_)
    - [r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9       @ train](#r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9___trai_n_)
        - [on-train-seq_0-0_9       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9/train](#on_train_seq_0_0_9___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9_train_)
        - [on-train-seq_0-10_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9/train](#on_train_seq_0_10_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9_train_)
    - [r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19       @ train](#r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19___trai_n_)
        - [on-train-0_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train](#on_train_0_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_)
        - [on-train-20_39       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train](#on_train_20_39___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_)
        - [on-val       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train](#on_val___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_)
    - [r-1280_640-p-640-sub-2.5-lac-bac-c4-fbb       @ train](#r_1280_640_p_640_sub_2_5_lac_bac_c4_fbb___trai_n_)
    - [r-1280_640-p-640-sub-2-lac-bac-fbb-vit_b       @ train](#r_1280_640_p_640_sub_2_lac_bac_fbb_vit_b___trai_n_)
    - [r-1280_640-p-640-sub-2-lac-bac-c4       @ train](#r_1280_640_p_640_sub_2_lac_bac_c4___trai_n_)
    - [r-1280_640-p-640-sub-2-lac-bac-c4-fbb       @ train](#r_1280_640_p_640_sub_2_lac_bac_c4_fbb___trai_n_)
    - [r-1280_640-p-640-sub-2-lac-bac       @ train](#r_1280_640_p_640_sub_2_lac_bac___trai_n_)
    - [r-1280_640-p-640-sub-5-lac-fbb       @ train](#r_1280_640_p_640_sub_5_lac_fbb___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-5-lac-fbb/train](#on_val_put___r_1280_640_p_640_sub_5_lac_fbb_train_)
        - [on-val       @ r-1280_640-p-640-sub-5-lac-fbb/train](#on_val___r_1280_640_p_640_sub_5_lac_fbb_train_)
        - [on-train       @ r-1280_640-p-640-sub-5-lac-fbb/train](#on_train___r_1280_640_p_640_sub_5_lac_fbb_train_)
    - [r-1280_640-p-640-sub-5-lac       @ train](#r_1280_640_p_640_sub_5_lac___trai_n_)
        - [on-val-put       @ r-1280_640-p-640-sub-5-lac/train](#on_val_put___r_1280_640_p_640_sub_5_lac_train_)
        - [on-val       @ r-1280_640-p-640-sub-5-lac/train](#on_val___r_1280_640_p_640_sub_5_lac_train_)
        - [on-train       @ r-1280_640-p-640-sub-5-lac/train](#on_train___r_1280_640_p_640_sub_5_lac_train_)
    - [r-1280_640-p-640-sub-8-lac-bac-fbb       @ train](#r_1280_640_p_640_sub_8_lac_bac_fbb___trai_n_)
        - [8470p_put       @ r-1280_640-p-640-sub-8-lac-bac-fbb/train](#8470p_put___r_1280_640_p_640_sub_8_lac_bac_fbb_train_)
    - [r-1280_640-p-640-sub-2-lac-fbb       @ train](#r_1280_640_p_640_sub_2_lac_fbb___trai_n_)
    - [r-1280_640-p-640-sub-2-lac-2d-fbb       @ train](#r_1280_640_p_640_sub_2_lac_2d_fbb___trai_n_)
- [train-rfm](#train_rfm_)
    - [p-1024-sub-8-lac-fbb       @ train-rfm](#p_1024_sub_8_lac_fbb___train_rf_m_)
        - [on-train       @ p-1024-sub-8-lac-fbb/train-rfm](#on_train___p_1024_sub_8_lac_fbb_train_rfm_)
        - [on-val       @ p-1024-sub-8-lac-fbb/train-rfm](#on_val___p_1024_sub_8_lac_fbb_train_rfm_)
    - [p-1024-sub-8-lac-2d-fbb       @ train-rfm](#p_1024_sub_8_lac_2d_fbb___train_rf_m_)
    - [p-1024-sub-8-mhd-fbb       @ train-rfm](#p_1024_sub_8_mhd_fbb___train_rf_m_)
    - [r-1280_640       @ train-rfm](#r_1280_640___train_rf_m_)
        - [p-640-sub-8-mhd-fbb       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_fbb___r_1280_640_train_rfm_)
            - [on-val       @ p-640-sub-8-mhd-fbb/r-1280_640/train-rfm](#on_val___p_640_sub_8_mhd_fbb_r_1280_640_train_rfm_)
        - [p-640-sub-8-mhd-1241-fbb       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_1241_fbb___r_1280_640_train_rfm_)
            - [on-val       @ p-640-sub-8-mhd-1241-fbb/r-1280_640/train-rfm](#on_val___p_640_sub_8_mhd_1241_fbb_r_1280_640_train_rf_m_)
        - [p-640-sub-8-mhd-1241-fbb-b64       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_1241_fbb_b64___r_1280_640_train_rfm_)
            - [on-val       @ p-640-sub-8-mhd-1241-fbb-b64/r-1280_640/train-rfm](#on_val___p_640_sub_8_mhd_1241_fbb_b64_r_1280_640_train_rf_m_)
        - [p-640-sub-8-mhd-1241-fbb-b54-zeg       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_1241_fbb_b54_zeg___r_1280_640_train_rfm_)
            - [on-val       @ p-640-sub-8-mhd-1241-fbb-b54-zeg/r-1280_640/train-rfm](#on_val___p_640_sub_8_mhd_1241_fbb_b54_zeg_r_1280_640_train_rf_m_)
        - [p-640-sub-8-mhd-1241-fbb-b16       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_1241_fbb_b16___r_1280_640_train_rfm_)
        - [p-640-sub-8-mhd-1241-fbb-b9       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_1241_fbb_b9___r_1280_640_train_rfm_)
        - [p-640-sub-8-mhd-fbb-no_aug       @ r-1280_640/train-rfm](#p_640_sub_8_mhd_fbb_no_aug___r_1280_640_train_rfm_)
            - [on-val       @ p-640-sub-8-mhd-fbb-no_aug/r-1280_640/train-rfm](#on_val___p_640_sub_8_mhd_fbb_no_aug_r_1280_640_train_rf_m_)
        - [p-640-sub-4-mhd-fbb       @ r-1280_640/train-rfm](#p_640_sub_4_mhd_fbb___r_1280_640_train_rfm_)

<!-- /MarkdownTOC -->

<a id="train_"></a>
# train
<a id="p_1024_sub_8_lac_fbb___trai_n_"></a>
## p-1024-sub-8-lac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,lac,batch-32,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc20,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,lac,batch-4,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc20,fbb

<a id="p_1024_sub_4_lac_bac_fbb___trai_n_"></a>
## p-1024-sub-4-lac-bac-fbb       @ train-->p2s_seg-ctscp
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-4,lac,bac,batch-2,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb

<a id="p_1024_res_640_sub_4_lac_bac_fbb___trai_n_"></a>
## p-1024-res-640-sub-4-lac-bac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-24,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-4,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb
```
watch tail -1 log/seg/resnet_640_ctscp-train-1024_1024-1024_1024-sub_4-bac-lac-res_640-batch_24-seq4k-voc5248-fbb-gdez/progress_log.txt
```
<a id="on_val_put___p_1024_res_640_sub_4_lac_bac_fbb_train_"></a>
### on-val-put       @ p-1024-res-640-sub-4-lac-bac-fbb/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-1024_1024-1024_1024-sub_4-bac-lac-res_640-batch_24-seq4k-voc5248-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-4,no_vid,logits,8470p_put-6

<a id="p_1024_res_640_sub_4_lac_bac_fbb_vit_b___trai_n_"></a>
## p-1024-res-640-sub-4-lac-bac-fbb-vit-b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb
```
watch tail -1 log/seg/vit_b_640_ctscp-train-1024_1024-1024_1024-sub_4-bac-lac-res_640-batch_8-seq4k-voc5248-fbb-gdez/progress_log.txt
```
<a id="on_val_put___p_1024_res_640_sub_4_lac_bac_fbb_vit_b_train_"></a>
### on-val-put       @ p-1024-res-640-sub-4-lac-bac-fbb-vit-b/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-1024_1024-1024_1024-sub_4-bac-lac-res_640-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-4,no_vid,8470p_put-12

<a id="p_1024_res_640_sub_4_lac_bac_vit_b___trai_n_"></a>
## p-1024-res-640-sub-4-lac-bac-vit-b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
`single gpu`
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248

<a id="p_1024_sub_4_lac_bac_c4___trai_n_"></a>
## p-1024-sub-4-lac-bac-c4       @ train-->p2s_seg-ctscp
`does not fit on 3090`
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-1024,ctscp-train,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248

<a id="p_1024_sub_4_lac_bac_c4_fbb___trai_n_"></a>
## p-1024-sub-4-lac-bac-c4-fbb       @ train-->p2s_seg-ctscp
`does not fit on 3090`
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-1024,ctscp-train,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb

<a id="p_1024_sub_4_lac_bac___trai_n_"></a>
## p-1024-sub-4-lac-bac       @ train-->p2s_seg-ctscp
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248

<a id="p_1024_sub_4_lac_bac_fbb___trai_n__1"></a>
## p-1024-sub-4-lac-bac-fbb       @ train-->p2s_seg-ctscp
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-4,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb


<a id="p_512_res_640_sub_4_lac_fbb_vit_b___trai_n_"></a>
## p-512-res-640-sub-4-lac-fbb-vit_b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-512:sub-4,lac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc19,fbb,gdez
```
watch tail -1 log/seg/vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez/progress_log.txt
```
`single gpu`
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,res-640,seg-p-512:sub-4,lac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc19,fbb
<a id="on_val_put___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_"></a>
### on-val-put       @ p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,8470p_put-24


<a id="on_test___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_"></a>
### on-test       @ p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp

`172550`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-test,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-172550
`190400`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-test,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-190400
`127925`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-test,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-127925
`136850`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-test,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-136850

<a id="on_val___p_512_res_640_sub_4_lac_fbb_vit_b_trai_n_"></a>
### on-val       @ p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
<a id="grs___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_"></a>
#### grs       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-190400

CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-181475

<a id="d3___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_"></a>
#### d3       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
`defer`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-172550,8470p,defer
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-163625,8470p,defer


CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-172550
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-163625

<a id="e5g___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_"></a>
#### e5g       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
`defer`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-154700,8470p,defer
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-145775,8470p,defer

CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-154700
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-145775

<a id="z170___on_val_p_512_res_640_sub_4_lac_fbb_vit_b_train_"></a>
#### z170       @ on-val/p-512-res-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
`defer`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-136850,8470p,defer
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-127925,8470p,defer

CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-136850
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-512_512-512_512-sub_4-lac-res_640-batch_8-seq4k-voc19-fbb-gdez,_eval_,ctscp-val,batch-24,save-vis-0,dbg-0,dyn-1,res-640,seg-p-512:sub-4,no_vid,iter-127925


<a id="r_640_sub_8_dm2_fbb___trai_n_"></a>
## r-640-sub-8-dm2-fbb       @ train-->p2s_seg-ctscp
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp6s0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-48,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc7k,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=eno1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-48,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc7k,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp0s25 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-48,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc7k,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp13s0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-48,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc7k,fbb,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_640-sub_8-dm2-mc-batch_48-seq3k-voc7k-fbb-gdez/progress_log.txt                                                            
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-6,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc7k,fbb
`dbg`
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,dm2,batch-1,dbg-1,dyn-1,dist-0,pt-1,seq3k,voc7k,fbb
<a id="on_val_put___r_640_sub_8_dm2_fbb_trai_n_"></a>
### on-val-put       @ r-640-sub-8-dm2-fbb/train-->p2s_seg-ctscp
`x99_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-dm2-mc-batch_48-seq3k-voc7k-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits,x99_put-4
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-dm2-mc-batch_48-seq3k-voc7k-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits,8470p_put-4
<a id="on_val___r_640_sub_8_dm2_fbb_trai_n_"></a>
### on-val       @ r-640-sub-8-dm2-fbb/train-->p2s_seg-ctscp
`local`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-dm2-mc-batch_48-seq3k-voc7k-fbb-gdez,_eval_,ctscp-val,batch-48,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits
<a id="on_train___r_640_sub_8_dm2_fbb_trai_n_"></a>
### on-train       @ r-640-sub-8-dm2-fbb/train-->p2s_seg-ctscp
`local`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-dm2-mc-batch_48-seq3k-voc7k-fbb-gdez,_eval_,ctscp-train,batch-48,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits


<a id="r_640_sub_8_lac_fbb___trai_n_"></a>
## r-640-sub-8-lac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,lac,batch-40,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc10,fbb,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_640-sub_8-lac-batch_40-seq3k-voc20-fbb-gdez/progress_log.txt                                                                
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-640:sub-8,lac,batch-5,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc10,fbb
<a id="8470p_put___r_640_sub_8_lac_fbb_trai_n_"></a>
### 8470p_put       @ r-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-lac-batch_40-seq3k-voc20-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits,8470p_put-4
<a id="on_val___r_640_sub_8_lac_fbb_trai_n_"></a>
### on-val       @ r-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
`local`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-lac-batch_40-seq3k-voc20-fbb-gdez,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits
<a id="on_train___r_640_sub_8_lac_fbb_trai_n_"></a>
### on-train       @ r-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
`local`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_640-sub_8-lac-batch_40-seq3k-voc20-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-640:sub-8,no_vid,logits

<a id="r_1280_640_p_640_sub_8_lac___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-80,dbg-0,dyn-1,dist-2,pt-1,seq2k,voc8192,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-8,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc8192


<a id="r_1280_640_p_640_sub_8_lac_fbb_b10___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-fbb-b10       @ train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-10,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc8192,fbb
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_10-seq2k-voc8192-fbb/progress_log.txt
```
<a id="on_val___r_1280_640_p_640_sub_8_lac_fbb_b10_train_"></a>
### on-val       @ r-1280_640-p-640-sub-8-lac-fbb-b10/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_10-seq2k-voc8192-fbb,_eval_,ctscp-val,batch-64,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits

<a id="r_1280_640_p_640_sub_8_lac_fbb_b20___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-fbb-b20       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-20,dbg-0,dyn-1,dist-1,pt-1,seq2k,voc8192,fbb
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_20-seq2k-voc8192-fbb/progress_log.txt
```
<a id="on_val___r_1280_640_p_640_sub_8_lac_fbb_b20_train_"></a>
### on-val       @ r-1280_640-p-640-sub-8-lac-fbb-b20/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_20-seq2k-voc8192-fbb,_eval_,ctscp-val,batch-64,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,d3

<a id="r_1280_640_p_640_sub_8_lac_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-80,dbg-0,dyn-1,dist-2,pt-1,seq2k,voc8192,fbb,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez/progress_log.txt                                   
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-10,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc8192,fbb
<a id="on_val_put___r_1280_640_p_640_sub_8_lac_fbb_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,8470p_put-4
`x99_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,x99_put-4
<a id="on_val___r_1280_640_p_640_sub_8_lac_fbb_train_"></a>
### on-val       @ r-1280_640-p-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,grs
`local`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits
<a id="on_train___r_1280_640_p_640_sub_8_lac_fbb_train_"></a>
### on-train       @ r-1280_640-p-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits
<a id="on_test___r_1280_640_p_640_sub_8_lac_fbb_train_"></a>
### on-test       @ r-1280_640-p-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid
<a id="iter_129574___on_test_r_1280_640_p_640_sub_8_lac_fbb_train_"></a>
#### iter-129574       @ on-test/r-1280_640-p-640-sub-8-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,8470p,iter-129574,defer
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_80-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,grs,iter-129574

<a id="r_1280_640_p_640_sub_8_lac_fbb_c4___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-fbb-c4       @ train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-2,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc8192,fbb

<a id="r_1280_640_p_640_sub_8_lac_fbb_vit_b___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-fbb-vit_b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-16,dbg-0,dyn-1,dist-2,pt-1,seq2k,voc8192,fbb,gdez
```
watch tail -1 log/seg/vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez/progress_log.txt
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc8192,fbb
<a id="on_val_put___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,8470p_put-6
<a id="on_val___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_"></a>
### on-val       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,grs
<a id="on_test___r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_"></a>
### on-test       @ r-1280_640-p-640-sub-8-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid
<a id="43524___on_test_r_1280_640_p_640_sub_8_lac_fbb_vit_b_train_"></a>
#### 43524       @ on-test/r-1280_640-p-640-sub-8-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,8470p,iter-43524,defer
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-lac-batch_16-seq2k-voc8192-fbb-gdez,_eval_,ctscp-test,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,grs,iter-43524

<a id="r_1280_640_p_640_sub_5_lac_fbb_vit_b___trai_n_"></a>
## r-1280_640-p-640-sub-5-lac-fbb-vit_b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc19b,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc19b,fbb


<a id="r_1280_640_p_640_sub_4_lac_fbb_vit_b___trai_n_"></a>
## r-1280_640-p-640-sub-4-lac-fbb-vit_b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-4,lac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc29,fbb,gdez
```
watch tail -1 log/seg/vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_4-lac-batch_8-seq4k-voc29-fbb-gdez/progress_log.txt
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-4,lac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc29,fbb
<a id="on_val_put___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_4-lac-batch_8-seq4k-voc29-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-4,no_vid,8470p_put-8
<a id="on_val___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_"></a>
### on-val       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_4-lac-batch_8-seq4k-voc29-fbb-gdez,_eval_,ctscp-val,batch-8,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-4,no_vid,grs
<a id="on_test___r_1280_640_p_640_sub_4_lac_fbb_vit_b_train_"></a>
### on-test       @ r-1280_640-p-640-sub-4-lac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_4-lac-batch_8-seq4k-voc29-fbb-gdez,_eval_,ctscp-test,batch-8,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-4,no_vid
`145080`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_4-lac-batch_8-seq4k-voc29-fbb-gdez,_eval_,ctscp-test,batch-8,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-4,no_vid,iter-145080,x99

<a id="r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b___trai_n_"></a>
## r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-2.5,lac,bac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
```
watch tail -1 log/seg/vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez/progress_log.txt
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-2.5,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb
<a id="on_val_put___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5,no_vid,8470p_put-12
<a id="on_val___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_"></a>
### on-val       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5,no_vid
<a id="on_train_0_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_"></a>
### on-train-0_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5:frame-0_19,no_vid
<a id="on_train_20_39___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_train_"></a>
### on-train-20_39       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5:frame-20_39,no_vid


<a id="r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9___trai_n_"></a>
## r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:seq-0:frame-0_9:p-640:sub-2.5,lac,bac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
```
watch tail -1 log/seg/vit_b_640_ctscp-train-resize_1280x640-0_9-640_640-640_640-seq_0_0-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez/progress_log.txt
```
<a id="on_train_seq_0_0_9___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9_train_"></a>
### on-train-seq_0-0_9       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9/train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-0_9-640_640-640_640-seq_0_0-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5:seq-0:frame-0_9,no_vid
<a id="on_train_seq_0_10_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_seq_0_0_9_train_"></a>
### on-train-seq_0-10_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-seq_0-0_9/train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-0_9-640_640-640_640-seq_0_0-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-8,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5:seq-0:frame-10_19,no_vid,grs


<a id="r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19___trai_n_"></a>
## r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:frame-0_19:p-640:sub-2.5,lac,bac,batch-8,dbg-0,dyn-1,dist-2,pt-1,seq4k,voc5248,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:frame-0_19:p-640:sub-2.5,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb
```
watch tail -1 log/seg/vit_b_640_ctscp-train-resize_1280x640-0_19-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez/progress_log.txt
```
<a id="on_train_0_19___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_"></a>
### on-train-0_19       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-0_19-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:frame-0_19:sub-2.5,no_vid
<a id="on_train_20_39___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_"></a>
### on-train-20_39       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-0_19-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:frame-20_39:sub-2.5,no_vid
<a id="on_val___r_1280_640_p_640_sub_2_5_lac_bac_fbb_vit_b_0_19_trai_n_"></a>
### on-val       @ r-1280_640-p-640-sub-2.5-lac-bac-fbb-vit_b-0_19/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-vit_b_640_ctscp-train-resize_1280x640-0_19-640_640-640_640-sub_2.5-bac-lac-batch_8-seq4k-voc5248-fbb-gdez,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-2.5,no_vid

<a id="r_1280_640_p_640_sub_2_5_lac_bac_c4_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-2.5-lac-bac-c4-fbb       @ train-->p2s_seg-ctscp
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-640,ctscp-train,seg-r-1280_640:p-640:sub-2.5,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq4k,voc5248,fbb

<a id="r_1280_640_p_640_sub_2_lac_bac_fbb_vit_b___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-bac-fbb-vit_b       @ train-->p2s_seg-ctscp
`does not fit on 3090`
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,vit_b-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq5k,voc7k,fbb

<a id="r_1280_640_p_640_sub_2_lac_bac_c4___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-bac-c4       @ train-->p2s_seg-ctscp
`does not fit on 3090`
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq5k,voc7k

<a id="r_1280_640_p_640_sub_2_lac_bac_c4_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-bac-c4-fbb       @ train-->p2s_seg-ctscp
`does not fit on 3090`
`single gpu`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet_c4-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq5k,voc7k,fbb

<a id="r_1280_640_p_640_sub_2_lac_bac___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-bac       @ train-->p2s_seg-ctscp
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,bac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq5k,voc7k

<a id="r_1280_640_p_640_sub_5_lac_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-5-lac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-40,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc19b,fbb,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_40-seq3k-voc19b-fbb-gdez/progress_log.txt
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-5,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc19b,fbb
<a id="on_val_put___r_1280_640_p_640_sub_5_lac_fbb_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-5-lac-fbb/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_40-seq3k-voc19b-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits,8470p_put-4
<a id="on_val___r_1280_640_p_640_sub_5_lac_fbb_train_"></a>
### on-val       @ r-1280_640-p-640-sub-5-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_40-seq3k-voc19b-fbb-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits,8470p
<a id="on_train___r_1280_640_p_640_sub_5_lac_fbb_train_"></a>
### on-train       @ r-1280_640-p-640-sub-5-lac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_40-seq3k-voc19b-fbb-gdez,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits


<a id="r_1280_640_p_640_sub_5_lac___trai_n_"></a>
## r-1280_640-p-640-sub-5-lac       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-32,dbg-0,dyn-1,dist-2,pt-1,seq3k,voc19b,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_32-seq3k-voc19b-gdez/progress_log.txt
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-5,lac,batch-4,dbg-0,dyn-1,dist-0,pt-1,seq3k,voc19b
<a id="on_val_put___r_1280_640_p_640_sub_5_lac_train_"></a>
### on-val-put       @ r-1280_640-p-640-sub-5-lac/train-->p2s_seg-ctscp
`8470p_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_32-seq3k-voc19b-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits,8470p_put-6
<a id="on_val___r_1280_640_p_640_sub_5_lac_train_"></a>
### on-val       @ r-1280_640-p-640-sub-5-lac/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_32-seq3k-voc19b-gdez,_eval_,ctscp-val,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits,8470p
<a id="on_train___r_1280_640_p_640_sub_5_lac_train_"></a>
### on-train       @ r-1280_640-p-640-sub-5-lac/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_5-lac-batch_32-seq3k-voc19b-gdez,_eval_,ctscp-train,batch-16,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-5,no_vid,logits


<a id="r_1280_640_p_640_sub_8_lac_bac_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-8-lac-bac-fbb       @ train-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,bac,batch-256,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc2k,fbb,gdez
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,lac,bac,batch-32,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc2k,fbb
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-bac-lac-batch_256-seq1k-voc2k-fbb-gdez/progress_log.txt
```
<a id="8470p_put___r_1280_640_p_640_sub_8_lac_bac_fbb_train_"></a>
### 8470p_put       @ r-1280_640-p-640-sub-8-lac-bac-fbb/train-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-sub_8-bac-lac-batch_256-seq1k-voc2k-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,no_vid,logits,8470p_put-6

<a id="r_1280_640_p_640_sub_2_lac_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-fbb       @ train-->p2s_seg-ctscp
`gives OOM`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq8k,voc109k,fbb
<a id="r_1280_640_p_640_sub_2_lac_2d_fbb___trai_n_"></a>
## r-1280_640-p-640-sub-2-lac-2d-fbb       @ train-->p2s_seg-ctscp
`gives OOM`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-2,lac,2d,batch-1,dbg-0,dyn-1,dist-0,pt-1,seq12k,voc7k,fbb
<a id="train_rfm_"></a>
# train-rfm
<a id="p_1024_sub_8_lac_fbb___train_rf_m_"></a>
## p-1024-sub-8-lac-fbb       @ train-rfm-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,rfm,rot,flip,batch-32,dbg-0,dyn-1,dist-2,pt-1,lac,mc,seq3k,fbb,voc20,cls_eq-1,zedg

CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,rfm,rot,flip,batch-8,dbg-0,dyn-1,dist-0,pt-1,lac,mc,seq3k,fbb,voc20,cls_eq-1
```
watch tail -1 log/seg/resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg/progress_log.txt
```
`dbg`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,rfm,rot,flip,batch-2,dbg-1,dyn-1,dist-0,pt-1,lac,mc,seq3k,fbb,voc20,cls_eq-1
<a id="on_train___p_1024_sub_8_lac_fbb_train_rfm_"></a>
### on-train       @ p-1024-sub-8-lac-fbb/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8,rfm,grs,no_vid,logits
`local`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8,rfm,no_vid,logits
`seq-0`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-train,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8:seq-0,rfm,no_vid,logits
`dbg`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-train,batch-2,save-vis-1,dbg-0,dyn-1,seg-p-1024:sub-8,rfm,grs,no_vid,logits
<a id="on_val___p_1024_sub_8_lac_fbb_train_rfm_"></a>
### on-val       @ p-1024-sub-8-lac-fbb/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8,rfm,grs,no_vid,logits
`local`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8,rfm,no_vid,logits
```
resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg/ckpt-*-ctscp-val-1024_1024-1024_1024-sub_8-lac/masks-batch_32

resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg/ckpt-*-val-1024_1024-1024_1024-sub_8-lac/masks-ctscp-batch_32

```
`defer`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-p-1024:sub-8,lac,seq3k,voc20,rfm,grs,defer
`dbg`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=m-resnet_1024_train-1024_1024-1024_1024-ctscp_train-rfm-rot-flip-batch_32-seq3k-fbb-voc20-cls_eq_1-zedg,_eval_,ctscp-val,batch-2,save-vis-0,dbg-1,dyn-1,seg-p-1024:sub-8,rfm,grs,no_vid,logits


<a id="p_1024_sub_8_lac_2d_fbb___train_rf_m_"></a>
## p-1024-sub-8-lac-2d-fbb       @ train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0,1 python3 run.py --cfg=configs/config_seg.py  --j5=train,resnet-1024,ctscp,seg-p-1024:sub-8,rfm,batch-32,dbg-0,dyn-1,dist-1,pt-1,2d,lac,mc,seq5k,voc3k,fbb,cls_eq-1
`dbg`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg.py  --j5=train,resnet-1024,ctscp,seg-p-1024:sub-8,rfm,batch-4,dbg-0,dyn-1,dist-1,pt-1,2d,lac,mc,seq5k,voc3k,fbb,cls_eq-1

<a id="p_1024_sub_8_mhd_fbb___train_rf_m_"></a>
## p-1024-sub-8-mhd-fbb       @ train-rfm-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,mhd,rfm,rot,flip,batch-32,dbg-0,dyn-1,dist-2,pt-1,seq15,voc_xyl-131,voc_c-22,fbb,zedg
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,mhd,rfm,rot,flip,batch-4,dbg-0,dyn-1,dist-0,pt-1,seq15,voc_xyl-131,voc_c-22,fbb
`smha (separate mha)`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,mhd,smha,rfm,rot,flip,batch-4,dbg-0,dyn-1,dist-0,pt-1,seq15,voc_xyl-131,voc_c-22,fbb
`seq-512`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,mhd,rfm,rot,flip,batch-6,dbg-0,dyn-1,dist-0,pt-1,voc_xyl-131,voc_c-22,fbb
`dbg`
python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-1024,ctscp-train,seg-p-1024:sub-8,mhd,rfm,rot,flip,batch-1,dbg-1,dyn-1,dist-0,pt-1,seq15,voc_xyl-131,voc_c-22,fbb

<a id="r_1280_640___train_rf_m_"></a>
## r-1280_640       @ train-rfm-->p2s_seg-ctscp
<a id="p_640_sub_8_mhd_fbb___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-fbb       @ r-1280_640/train-rfm-->p2s_seg-ctscp
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp6s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=eno1 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp0s25 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp13s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez

```
watch tail -1
log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_72-seq1k-fbb-zedg
/progress_log.txt     

mv log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_72-seq1k-fbb-zedg log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_72-seq1k-fbb-gdez     
```

`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-9,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb
`dbg`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,rot,flip,batch-1,dbg-1,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb
```
watch tail -1 
log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_9-seq1k-fbb
/progress_log.txt
```
<a id="on_val___p_640_sub_8_mhd_fbb_r_1280_640_train_rfm_"></a>
#### on-val       @ p-640-sub-8-mhd-fbb/r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_72-seq1k-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits,x99_put
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-rot-flip-batch_72-seq1k-fbb-gdez,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits


<a id="p_640_sub_8_mhd_1241_fbb___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-1241-fbb       @ r-1280_640/train-rfm-->p2s_seg-ctscp
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp6s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=eno1 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp0s25 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp13s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-72,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,gdez
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_72-seq1k-fbb-gdez/progress_log.txt     
```
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-9,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb
`dbg`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-1,dbg-1,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb
<a id="on_val___p_640_sub_8_mhd_1241_fbb_r_1280_640_train_rf_m_"></a>
#### on-val       @ p-640-sub-8-mhd-1241-fbb/r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_72-seq1k-fbb-gdez,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits,x99_put
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_72-seq1k-fbb-gdez,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits


<a id="p_640_sub_8_mhd_1241_fbb_b64___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-1241-fbb-b64       @ r-1280_640/train-rfm-->p2s_seg-ctscp
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp6s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-64,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zedg
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=eno1 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-64,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zedg
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp0s25 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-64,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zedg
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp13s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-64,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zedg
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_64-seq1k-fbb-zedg/progress_log.txt                                     
```
<a id="on_val___p_640_sub_8_mhd_1241_fbb_b64_r_1280_640_train_rf_m_"></a>
#### on-val       @ p-640-sub-8-mhd-1241-fbb-b64/r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_64-seq1k-fbb-zedg,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits,x99_put
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_64-seq1k-fbb-zedg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,logits

<a id="p_640_sub_8_mhd_1241_fbb_b54_zeg___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-1241-fbb-b54-zeg       @ r-1280_640/train-rfm-->p2s_seg-ctscp
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp6s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-54,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zeg
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp0s25 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-54,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zeg
NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=enp13s0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-54,dbg-0,dyn-1,dist-2,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb,zeg
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg/progress_log.txt     

log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg 
```
<a id="on_val___p_640_sub_8_mhd_1241_fbb_b54_zeg_r_1280_640_train_rf_m_"></a>
#### on-val       @ p-640-sub-8-mhd-1241-fbb-b54-zeg/r-1280_640/train-rfm-->p2s_seg-ctscp
`d3`
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,grs
`x99_put`
CUDA_VISIBLE_DEVICES= python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid,x99_put
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg,_eval_,ctscp-val,batch-32,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid
`dbg`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd_1241-rfm-rot-flip-batch_54-seq1k-fbb-zeg,_eval_,ctscp-val,batch-1,save-vis-0,dbg-1,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid


<a id="p_640_sub_8_mhd_1241_fbb_b16___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-1241-fbb-b16       @ r-1280_640/train-rfm-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-16,dbg-0,dyn-1,dist-1,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb

<a id="p_640_sub_8_mhd_1241_fbb_b9___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-1241-fbb-b9       @ r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd-1241,rfm,rot,flip,batch-9,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb

<a id="p_640_sub_8_mhd_fbb_no_aug___r_1280_640_train_rfm_"></a>
### p-640-sub-8-mhd-fbb-no_aug       @ r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-8,mhd,rfm,batch-9,dbg-0,dyn-1,dist-0,pt-1,seq1k,voc_xyl-86,voc_c-25,fbb
```
watch tail -1 log/seg/resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-batch_9-seq1k-fbb/progress_log.txt
```
<a id="on_val___p_640_sub_8_mhd_fbb_no_aug_r_1280_640_train_rf_m_"></a>
#### on-val       @ p-640-sub-8-mhd-fbb-no_aug/r-1280_640/train-rfm-->p2s_seg-ctscp
CUDA_VISIBLE_DEVICES=1 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=m-resnet_640_ctscp-train-resize_1280x640-640_640-640_640-mhd-rfm-batch_9-seq1k-fbb/,_eval_,ctscp-val,batch-2,save-vis-0,dbg-0,dyn-1,seg-r-1280_640:p-640:sub-8,mhd,rfm,no_vid


<a id="p_640_sub_4_mhd_fbb___r_1280_640_train_rfm_"></a>
### p-640-sub-4-mhd-fbb       @ r-1280_640/train-rfm-->p2s_seg-ctscp
python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-4,mhd,rfm,rot,flip,batch-32,dbg-0,dyn-1,dist-2,pt-1,seq2k,voc_xyl-166,voc_c-25,fbb,zedg
`single gpu`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-4,mhd,rfm,rot,flip,batch-6,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc_xyl-166,voc_c-25,fbb
`sxyl`
CUDA_VISIBLE_DEVICES=0 python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-4,mhd,rfm,rot,flip,batch-6,dbg-0,dyn-1,dist-0,pt-1,seq2k,voc_xyl-166,voc_c-25,fbb,sxyl
`dbg`
python3 run.py --cfg=configs/config_seg_mhd.py  --j5=_train_,resnet-640,ctscp-train,seg-r-1280_640:p-640:sub-4,mhd,rfm,batch-1,dbg-1,dyn-1,dist-0,pt-1,seq2k,voc_xyl-166,voc_c-25,fbb
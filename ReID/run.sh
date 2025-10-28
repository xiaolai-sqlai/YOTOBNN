## market1501
python train.py --net ibn-birealnet50_act-0_weight-1_ste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.948634 top5:0.980701 top10:0.988124 mAP:0.873542
python train.py --net ibn-birealnet50_act-0_weight-1_adaste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.950119 top5:0.980998 top10:0.987827 mAP:0.873698
python train.py --net ibn-birealnet50_act-0_weight-1_adabin --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.946853 top5:0.982482 top10:0.990202 mAP:0.863121
python train.py --net ibn-birealnet50_act-0_weight-1_reste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.951494 top5:0.980404 top10:0.989014 mAP:0.873461
python train.py --net ibn-birealnet50_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.953385 top5:0.981888 top10:0.988124 mAP:0.874129
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.953869 top5:0.981888 top10:0.989014 mAP:0.884454
## dukemtmc
python train.py --net ibn-birealnet50_act-0_weight-1_ste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.890036 top5:0.942549 top10:0.956014 mAP:0.773766
python train.py --net ibn-birealnet50_act-0_weight-1_adaste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.890485 top5:0.942101 top10:0.957361 mAP:0.772267
python train.py --net ibn-birealnet50_act-0_weight-1_adabin --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.874776 top5:0.942101 top10:0.954668 mAP:0.755563
python train.py --net ibn-birealnet50_act-0_weight-1_reste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.885996 top5:0.938510 top10:0.953321 mAP:0.771031
python train.py --net ibn-birealnet50_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.894524 top5:0.945242 top10:0.957810 mAP:0.777848
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset dukemtmc --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.899115 top5:0.944794 top10:0.958707 mAP:0.788298
## npdetected
python train.py --net ibn-birealnet50_act-0_weight-1_ste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.777571 top5:0.888571 top10:0.930000 mAP:0.732808
python train.py --net ibn-birealnet50_act-0_weight-1_adaste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.763571 top5:0.887143 top10:0.929286 mAP:0.728468
python train.py --net ibn-birealnet50_act-0_weight-1_adabin --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.743571 top5:0.870714 top10:0.920000 mAP:0.704344
python train.py --net ibn-birealnet50_act-0_weight-1_reste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.767857 top5:0.885000 top10:0.927143 mAP:0.732616
python train.py --net ibn-birealnet50_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.780714 top5:0.900000 top10:0.933571 mAP:0.738372
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset npdetected --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.787143 top5:0.900000 top10:0.940000 mAP:0.748716
## nplabeled
python train.py --net ibn-birealnet50_act-0_weight-1_ste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.790714 top5:0.904286 top10:0.947857 mAP:0.759808
python train.py --net ibn-birealnet50_act-0_weight-1_adaste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.796429 top5:0.907143 top10:0.945000 mAP:0.758320
python train.py --net ibn-birealnet50_act-0_weight-1_adabin --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.768571 top5:0.891429 top10:0.941429 mAP:0.731142
python train.py --net ibn-birealnet50_act-0_weight-1_reste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.791429 top5:0.902857 top10:0.942143 mAP:0.762058
python train.py --net ibn-birealnet50_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.803571 top5:0.909286 top10:0.951429 mAP:0.763318
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 32 --lr 1.5e-1 --wd 7e-4 --dataset nplabeled --gpus 0 --epochs 5,175 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 15
top1:0.804286 top5:0.914286 top10:0.943571 mAP:0.773342
## msmt17
python train.py --net ibn-birealnet50_act-0_weight-1_ste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.807359 top5:0.889527 top10:0.919719 mAP:0.585093
python train.py --net ibn-birealnet50_act-0_weight-1_adaste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.804614 top5:0.892186 top10:0.919633 mAP:0.583779
python train.py --net ibn-birealnet50_act-0_weight-1_adabin --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.769620 top5:0.871516 top10:0.903594 mAP:0.530308
python train.py --net ibn-birealnet50_act-0_weight-1_reste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 0.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.807188 top5:0.894588 top10:0.918947 mAP:0.585704
python train.py --net ibn-birealnet50_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.808989 top5:0.896646 top10:0.922120 mAP:0.584465
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.823827 top5:0.902136 top10:0.925551 mAP:0.608233

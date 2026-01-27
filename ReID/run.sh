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
top1:0.951900 top5:0.981591 top10:0.991390 mAP:0.882249
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 8.0e-2 --wd 7e-4 --dataset market1501 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.956948 top5:0.982482 top10:0.989311 mAP:0.888277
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
top1:0.898115 top5:0.944794 top10:0.960503 mAP:0.792707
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
top1:0.811219 top5:0.898019 top10:0.923149 mAP:0.595780
python train.py --net ibn-birealnet101_act-0_weight-1_gste --img-height 384 --img-width 128 --batch-size 24 --lr 5.0e-2 --wd 7e-4 --dataset msmt17 --gpus 0 --epochs 5,100 --erasing 0.40 --num-part 2 --feat-num 512 --alpha2 1.00 --freeze stem --dataset-root /dev/shm --ema-ratio 0.80 --ema-extra 20
top1:0.826658 top5:0.905138 top10:0.929153 mAP:0.619884
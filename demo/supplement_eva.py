# _*_ coding: utf-8 _*_
# @Time    :2022/7/12 16:38
# @Author  :LiuZhihao
# @File    :supplement.py

# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp
import tempfile
from argparse import ArgumentParser
import motmetrics as mm
import mmcv

from mmtrack.apis import inference_mot, init_model
import cv2
import xml.etree.ElementTree as ET
import torch
import numpy as np
import json
import time
from utils.matching_pure import matching, calculate_cent_corner_pst
from utils.common import read_xml_r, all_nms, get_matched_ids_frame1, get_matched_ids, A_same_target_refresh_same_ID, B_same_target_refresh_same_ID, same_target_refresh_same_ID
from utils.trans_matrix import supp_compute_transf_matrix as compute_transf_matrix
from utils.supplement import not_matched_supplement, low_confidence_target_refresh_same_ID



def main():
    parser = ArgumentParser()
    parser.add_argument('--output_dir', default="./demo/eval/test/cvmott_0202/", help='output_dir')
    
    parser.add_argument('--input', default='../Dataset/MDMT/test/1/',help='input video file or folder')
    # parser.add_argument('--input', default='../mydev/home/wjy/Air-Co-Pred-MDMT/test/1/',help='input video file or folder')

    parser.add_argument('--xml_dir', default='../Dataset/MDMT/new_xml/',help='input xml file of the groundtruth')
    # parser.add_argument('--xml_dir', default='../mydev/home/wjy/Air-Co-Pred-MDMT/new_xml/',help='input xml file of the groundtruth')

    parser.add_argument('--result_dir', default='../mydev/home/wjy/mdmt_result/MDMT/json_resultfiles/', help='result_dir name, no "/" in the end')
    parser.add_argument('--method', default='0204_CvMOTT_ds_deform_bytetrack_mdmt', help='the output directory name used in result_dir')

    # 导入gt文件
    parser.add_argument('--gt_files_dir',  default = "./demo/txt/gt_true", help='gt_files_dir')  # "./demo/txt/gt_true_air_co_pred"
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.0,
        help='The threshold of score to filter bboxes.')
    parser.add_argument(
        '--device', default='cuda:0', help='device used for inference')

    parser.add_argument('--fps', default=10, help='FPS of the output video')
    args = parser.parse_args()


    sequences1 = ["26-1", "31-1", "34-1", "48-1", "52-1", "55-1", "56-1", "57-1", "59-1", "61-1", "62-1", "68-1","71-1", "73-1"]
    sequences2 = ["26-2", "31-2", "34-2", "48-2", "52-2", "55-2", "56-2", "57-2", "59-2", "61-2", "62-2", "68-2", "71-2", "73-2"]
    # sequences1 = ['0007-1', '0008-1', '0009-1', '0023-1', '0024-1', '0027-1', '0029-1', '0036-1', '0056-1', '0058-1', '0060-1', '0063-1', '0071-1', '0109-1', '0140-1', '0152-1', '0164-1', '0174-1', '0189-1', '0190-1']
    # sequences2 = ['0007-2', '0008-2', '0009-2', '0023-2', '0024-2', '0027-2', '0029-2', '0036-2', '0056-2', '0058-2', '0060-2', '0063-2', '0071-2', '0109-2', '0140-2', '0152-2', '0164-2', '0174-2', '0189-2', '0190-2']

    frames = [300, 360, 300, 700, 360, 151, 400, 490, 700, 270, 700, 310, 250, 592]
    # frames = [40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40]

    #json-->txt
    input_dir = "{}/{}/".format(args.result_dir, args.method)
    output_dir = args.output_dir
    # input_dir = "./json_resultfiles/Firstframe_initialized_bytetrack_autoassign_full_mdmt-private-half/"

    json_files_dirs = os.listdir(input_dir)

    for file in json_files_dirs:
        # print(file)
        if "txt" in file or "ipynb" in file:
            continue
        # if file not in ["26-1.json", "26-2.json"]:
        #     continue
        json_dir = os.path.join(input_dir, file)
        sequence = json_dir.split("/")[-1]
        sequence = sequence.split(".")[0]
        # print(sequence)
        # print(json_dir)
        n = 0
        maxID = 0
        with open(json_dir) as f:
            load_json = json.load(f)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            with open("{0}/{1}.txt".format(output_dir, sequence), "w") as f_txt:
                # 两个循环分别遍历字典的键值对
                for (key, values) in load_json.items():
                    for value in values:
                        maxID = max(maxID, value[0])
                        # print(maxID)
                while n <= maxID:
                    for (key, values) in load_json.items():
                        # print(key)
                        frame = key.split("=")[-1]
                        # 先找ID=1的
                        for value in values:
                            if value[0] == n:
                                string_line = "{0},{1},{2},{3},{4},{5},{6},{7},{8}\n".format(int(frame), int(value[0]),
                                                                                             value[1], value[2],
                                                                                             value[3] - value[1],
                                                                                             value[4] - value[2],
                                                                                             int(1),
                                                                                             int(1), int(1))
                                f_txt.write(string_line)

                        # if key == "frame={}".format(n):
                        #     print("bigin")

                        # for value in values:
                        #     # print(value)
                        #     frame = key.split("=")[-1]
                        #     string_line = "{0},{1},{2},{3},{4},{5},{6},{7},{8}\n".format(frame, value[0], value[1], value[2], value[3], value[4], int(1), int(3), int(1))
                        #     f_txt.write(string_line)
                    n += 1


    # 评价指标
    metrics = list(mm.metrics.motchallenge_metrics)

    # gt=mm.io.loadtxt(gt_file, fmt="mot15-2D", min_confidence=1)
    # ts=mm.io.loadtxt(ts_file, fmt="mot15-2D")


    idf11_sum = 0
    mota_sum = 0
    nn = 0
    idf11_sum = []
    mota_sum = []
    lsdir = os.listdir(output_dir)
    lsdir.sort()
    print(lsdir)
    for ts_file_dir in lsdir:

        if "-1" in ts_file_dir:
            name = ts_file_dir.split(".")[0]
            ind_ = sequences1.index(name)
            frame = frames[ind_]
            # continue
        elif "-2" in ts_file_dir:
            name = ts_file_dir.split(".")[0]
            ind_ = sequences2.index(name)
            frame = frames[ind_]
            # continue
        else:
            continue
        gt_files_dir = args.gt_files_dir
        gt_file = os.path.join(gt_files_dir, ts_file_dir)
        ts_file = os.path.join(output_dir, ts_file_dir)
        gt = mm.io.loadtxt(gt_file, min_confidence=1)
        ts = mm.io.loadtxt(ts_file)
        name = os.path.splitext(os.path.basename(ts_file))[0]
        # 计算单个acc
        acc = mm.utils.compare_to_groundtruth(gt, ts, 'iou', distth=0.5)

        mh = mm.metrics.create()
        summary = mh.compute(acc, metrics=metrics, name=name)
        # print(summary["idf1"])
        idf11 = float(summary["idf1"])
        mota = float(summary["mota"])
        idf11_sum.append(idf11)
        mota_sum.append(mota)
        nn =nn+ 1
        print(idf11)
        print(mota)
        print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
    idf11_averagee = sum(idf11_sum) / nn
    mota_averagee = sum(mota_sum) / nn
    Aidf1 = 0
    Bidf1 = 0
    for i in range(len(idf11_sum)):
        if i % 2 == 0:
            Aidf1 += idf11_sum[i]
        else:
            Bidf1 += idf11_sum[i]

    Aidf1 = 2 * Aidf1 / nn
    Bidf1 = 2 * Bidf1 / nn

    Amota = 0
    Bmota = 0
    for i in range(len(mota_sum)):
        if i % 2 == 0:
            Amota += mota_sum[i]
        else:
            Bmota += mota_sum[i]

    Amota = 2 * Amota / nn
    Bmota = 2 * Bmota / nn

    print('idf11_averagee:', idf11_averagee)
    print('mota_averagee:', mota_averagee)
    print("A idf1:", Aidf1)
    print("B idf1:", Bidf1)
    print("A mota:", Amota)
    print("B mota:", Bmota)


if __name__ == '__main__':
    main()

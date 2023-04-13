import io_utils as io
import random
import os
path = '/home/yuanhuang/quality_yuan/data'
data_path = 'train.jsonl'
p1='/home/yuanhuang/MNSP_data/mnsp_3000000'
data_path = os.path.join(p1,data_path)

qual_path = 'gtr-t5-base_question/train.jsonl'
qual_val = 'gtr-t5-base_question/validation.jsonl'
qual_test = 'gtr-t5-base_question/test.jsonl'
qual_path = os.path.join(path,qual_path)
in_data = io.read_jsonl(data_path)
qual_data = io.read_jsonl(qual_path)
qual_val = io.read_jsonl(os.path.join(path,qual_val))
qual_test = io.read_jsonl(os.path.join(path,qual_test))
in_data = random.sample(in_data, 30000)
epoch = 1000
qual_idx = []
for i in range(epoch):
    qual_idx.append(i*32)
m = len(qual_data)
keys = in_data[0].keys()
for i in range(30000):
    if i in qual_idx:
        q = {}
        for k in keys:
            if 'this' in k:
                continue
            q[k] = str(qual_data[i % m][k])
        in_data[i] = q
for i in qual_val:
    q = {}
    for k in keys:
        if 'this' in k:
            continue
        q[k] = str(i[k])
    i = q
out_path = 'multi30k/train.jsonl'
out_path = os.path.join(path,out_path)
io.write_jsonl(in_data,out_path)
io.write_jsonl(qual_val,os.path.join(path,'multi30k/validation.jsonl'))




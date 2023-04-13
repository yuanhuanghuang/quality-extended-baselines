import utils.io_utils as io
import os
phases = ['train.jsonl','validation.jsonl']
path  = ''
out_path = '/context_only'
for phase in phases:
    data_path = os.path.join(path,phase)
    data= io.read_jsonl(data_path)
    for x in data:
        data['query'] = ''
    io.write_jsonl(data,os.path.join(out_path,phase))
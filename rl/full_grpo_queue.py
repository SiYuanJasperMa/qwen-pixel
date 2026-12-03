"""Auditable single-owner control channel; no unknown RPC is replayed."""
import hashlib
import json
import os
from pathlib import Path
import time

ALLOWED={'init_weight_transfer_engine','start_weight_update','update_weights',
         'finish_weight_update','shutdown_weight_transfer_engine','sample_group','shutdown'}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def request_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


class QueueClient:
    def __init__(self,directory,run_id,timeout=1800):
        self.directory=Path(directory);self.run_id=run_id;self.timeout=timeout;self.sequence=0;self.blocked=False
        if list((self.directory/'requests').glob('*.json')):
            raise ValueError('Existing RPC history must be inspected; do not relaunch or replay')

    def call(self,method,payload=None):
        if self.blocked:raise RuntimeError('Previous RPC failed or is unknown; inspect before any further request')
        if method not in ALLOWED:raise ValueError('Unsupported control request')
        self.sequence+=1;key=f'{self.sequence:06d}'
        request={'run_id':self.run_id,'sequence':self.sequence,'method':method,
                 'payload':payload or {}}
        digest=request_digest(request)
        path=self.directory/'requests'/(key+'.json')
        response=self.directory/'responses'/(key+'.json')
        if path.exists() or response.exists():raise ValueError('RPC receipt already exists')
        write(path,{**request,'request_sha256':digest})
        deadline=time.monotonic()+self.timeout
        while not response.exists():
            if time.monotonic()>deadline:
                self.blocked=True
                write(self.directory/'unknown'/(key+'.json'),{'request_sha256':digest,'status':'outcome_unknown'})
                raise TimeoutError('RPC outcome unknown; preserve request, do not replay')
            time.sleep(.1)
        value=json.loads(response.read_text())
        if value.get('request_sha256')!=digest or value.get('run_id')!=self.run_id:
            self.blocked=True
            raise ValueError('RPC reply belongs to a different request or run')
        if value.get('status')!='complete':
            self.blocked=True
            raise RuntimeError('Worker request failed: '+str(value.get('error')))
        return value.get('result')

    def init_weight_transfer_engine(self,init_info):return self.call('init_weight_transfer_engine',{'init_info':init_info})
    def start_weight_update(self):return self.call('start_weight_update')
    def update_weights(self,update_info):return self.call('update_weights',{'update_info':update_info})
    def finish_weight_update(self):return self.call('finish_weight_update')
    def shutdown_weight_transfer_engine(self):return self.call('shutdown_weight_transfer_engine')

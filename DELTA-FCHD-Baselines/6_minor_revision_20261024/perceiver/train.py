from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time,traceback,warnings,subprocess
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import f1_score,accuracy_score,roc_auc_score,confusion_matrix

BASE=Path(__file__).resolve().parent
VENDOR=BASE/'vendor/perceiver-multi-modality-pytorch'
sys.path.insert(0,str(VENDOR))
from perceiver_pytorch.multi_modality_perceiver import MultiModalityPerceiver,InputModality
CFG=json.loads((BASE/'protocol.json').read_text())
CACHE=BASE.parent/'cache'
PLANES=['Abdomen','4CH','LVOT','RVOT','3VT']
DEVICE=torch.device('cuda:0')
torch.set_num_threads(2)
warnings.filterwarnings('ignore',message='.*use_reentrant.*')
warnings.filterwarnings('ignore',message='None of the inputs have requires_grad.*')
warnings.filterwarnings('ignore',message='torch.meshgrid:.*')

def save(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def make_model():
    settings=CFG['model'].copy();bands=settings.pop('num_freq_bands');freq=settings.pop('max_freq')
    modalities=[InputModality(name=p,input_channels=768,input_axis=2,num_freq_bands=bands,max_freq=freq) for p in PLANES]
    modalities.append(InputModality(name='video',input_channels=768,input_axis=3,num_freq_bands=bands,max_freq=freq))
    return MultiModalityPerceiver(modalities=tuple(modalities),num_classes=2,**settings)

class Cases(Dataset):
    def __init__(self,split):
        manifest=json.loads((CACHE/'manifest.json').read_text())
        self.rows=sorted([r for r in manifest['cases'] if r['split']==split],key=lambda r:r['case_id'])
        self.memory=None
    def preload(self):
        import psutil
        estimated=len(self.rows)*37*224*224*3
        if psutil.virtual_memory().available>estimated+8*1024**3:
            self.memory=[]
            for r in self.rows:
                with np.load(CACHE/r['cache']) as z:self.memory.append((torch.from_numpy(z['images'].copy()),torch.from_numpy(z['video'].copy())))
            print(json.dumps(dict(stage='preloaded',cases=len(self.rows),bytes=estimated)),flush=True)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index]
        if self.memory is not None:return *self.memory[index],r['label'],r['case_id']
        with np.load(CACHE/r['cache']) as z:
            return torch.from_numpy(z['images'].copy()),torch.from_numpy(z['video'].copy()),r['label'],r['case_id']

def inputs(images,video,grad_input=False):
    images=images.to(DEVICE,dtype=torch.float32).div_(127.5).sub_(1)
    video=video.to(DEVICE,dtype=torch.float32).div_(127.5).sub_(1)
    b=images.shape[0]
    images=images.reshape(b,5,14,16,14,16,3).permute(0,1,2,4,3,5,6).reshape(b,5,14,14,768)
    video=video.reshape(b,32,14,16,14,16,3).permute(0,1,2,4,3,5,6).reshape(b,32,14,14,768)
    if grad_input:images.requires_grad_(True);video.requires_grad_(True)
    values={**{p:images[:,i] for i,p in enumerate(PLANES)},'video':video}
    if grad_input:
        for value in values.values():value.retain_grad()
    return values

@torch.no_grad()
def evaluate(model,loader):
    model.eval();labels=[];probabilities=[];ids=[]
    for image,video,y,caseids in loader:
        probabilities.extend(model(inputs(image,video)).softmax(1).cpu().numpy())
        labels.extend(y.tolist());ids.extend(caseids)
    prob=np.array(probabilities);y=np.array(labels);pred=prob.argmax(1);cm=confusion_matrix(y,pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    metric=dict(n=len(y),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),
        auroc=float(roc_auc_score(y,prob[:,1])),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),confusion_matrix=cm.tolist())
    return metric,ids,y,prob

def main(smoke=False):
    out=BASE/('smoke' if smoke else 'runs');out.mkdir(exist_ok=True)
    if not smoke and (out/'completed.json').exists():raise RuntimeError('Completed experiment exists; will not repeat Test')
    settings=CFG['training'];seed=settings['seed']
    torch.manual_seed(seed);np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.36,0)
    model=make_model().to(DEVICE)
    n=sum(p.numel() for p in model.parameters());assert all(p.requires_grad for p in model.parameters())
    commit=(VENDOR/'SOURCE_COMMIT.txt').read_text().strip()
    save(out/'provenance.json',dict(protocol_sha256=digest(BASE/'protocol.json'),script_sha256=digest(Path(__file__)),
        vendor_commit=commit,parameters=n,trainable_parameters=n,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        cache_manifest_sha256=digest(CACHE/'manifest.json'),configuration=CFG))
    train=Cases('Train');val=Cases('Val');assert len(train)==521 and len(val)==77
    counts=np.bincount([r['label'] for r in train.rows],minlength=2)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(len(train)/(2*counts),device=DEVICE,dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    if smoke:
        image,video,y,_=next(iter(DataLoader(train,batch_size=settings['batch_size'],shuffle=False)))
        data=inputs(image,video,True);start=time.time();model.train();logits=model(data);loss=criterion(logits,y.to(DEVICE));loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        gradients={name:float(value.grad.abs().sum()) for name,value in data.items() if value.grad is not None}
        assert len(gradients)==6 and all(value>0 for value in gradients.values())
        result=dict(passed=True,loss=float(loss.detach()),parameters=n,seconds=time.time()-start,peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,input_gradients=gradients)
        save(out/'smoke.json',result);print(json.dumps(result),flush=True);return
    train.preload();val.preload()
    train_loader=DataLoader(train,batch_size=settings['batch_size'],shuffle=True,num_workers=0)
    val_loader=DataLoader(val,batch_size=settings['batch_size'],shuffle=False,num_workers=0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=settings['maximum_epochs'])
    best=-1;best_epoch=0;stale=0;history=[];started=time.time()
    for epoch in range(1,settings['maximum_epochs']+1):
        model.train();total=0.;seen=0;epoch_start=time.time()
        for step,(image,video,y,_) in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True)
            logits=model(inputs(image,video));loss=criterion(logits,y.to(DEVICE));assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip_norm']);optimizer.step()
            total+=float(loss.detach())*len(y);seen+=len(y)
            if step%25==0:save(out/'status.json',dict(stage='training',epoch=epoch,step=step,total_steps=len(train_loader),elapsed=time.time()-started))
        metric,_,_,_=evaluate(model,val_loader);scheduler.step()
        record=dict(epoch=epoch,train_loss=total/seen,validation_macro_f1=metric['macro_f1'],validation_accuracy=metric['accuracy'],seconds=time.time()-epoch_start)
        history.append(record)
        if metric['macro_f1']>best:
            best=metric['macro_f1'];best_epoch=epoch;stale=0
            torch.save(dict(model=model.state_dict(),epoch=epoch,validation=metric,protocol=CFG),out/'best_model.pth')
        else:stale+=1
        with (out/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(record));writer.writeheader();writer.writerows(history)
        save(out/'status.json',dict(stage='epoch_complete',**record,best_epoch=best_epoch,best_validation_macro_f1=best,stale=stale))
        print(json.dumps(dict(**record,best_epoch=best_epoch,best_validation_macro_f1=best)),flush=True)
        if epoch>=settings['minimum_epochs'] and stale>=settings['patience']:break
    selected=torch.load(out/'best_model.pth',map_location=DEVICE,weights_only=True);model.load_state_dict(selected['model'])
    validation=evaluate(model,val_loader)
    test=evaluate(model,DataLoader(Cases('Test'),batch_size=settings['batch_size'],shuffle=False,num_workers=0))
    save(out/'metrics.json',dict(model='MultiModalityPerceiver',selected_epoch=best_epoch,epochs_run=len(history),validation=validation[0],test=test[0],parameters=n))
    with (out/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['case_id','split','label','prob_abnormal','prediction'])
        for split,output in [('Val',validation),('Test',test)]:
            _,ids,labels,prob=output
            for cid,label,p in zip(ids,labels,prob):writer.writerow([cid,split,int(label),float(p[1]),int(p.argmax())])
    save(out/'completed.json',dict(completed=True,seconds=time.time()-started));save(out/'status.json',dict(stage='complete',test=test[0]))
    print(json.dumps(dict(stage='complete',test=test[0])),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--cache',type=Path,default=CACHE);args=parser.parse_args();CACHE=args.cache
    try:main(args.smoke)
    except Exception:
        folder=BASE/('smoke' if args.smoke else 'results');folder.mkdir(exist_ok=True)
        save(folder/'failure.json',dict(traceback=traceback.format_exc()));raise

"""道路病害检测模型的训练、权重加载和单图推理。"""
from pathlib import Path
import os, sys, json, argparse, random, time
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_AUTOINSTALL','false')
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'vendor'))
import torch
import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import yaml_load
from ultralytics.data.build import build_yolo_dataset, build_dataloader
from paper_core.dynamic_weighting import DynamicWeightedLoss
from paper_core.obj_aux_loss import ObjAuxDynamicLoss
from paper_core.kmnms import kmnms

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def device_from(value):
    if value=='auto':value='cuda:0' if torch.cuda.is_available() else 'cpu'
    return torch.device(value)

def build_model(config, device):
    model=DetectionModel(config,nc=config['nc'],verbose=False).to(device)
    model.add_module('dynamic_weighting',DynamicWeightedLoss().to(device))
    return model

def load_checkpoint(path):
    # PyTorch 2.0 使用 pickle 反序列化，请仅加载来源可信的权重。
    with Path(path).open('rb') as f:return torch.load(f,map_location='cpu')

def train(args):
    torch.manual_seed(args.seed);random.seed(args.seed);torch.set_num_threads(args.threads)
    dev=device_from(args.device)
    data_path=Path(args.data).resolve();data=yaml_load(data_path)
    data_root=Path(data.get('path','.'))
    if not data_root.is_absolute():data_root=data_path.parent/data_root
    data['path']=str(data_root.resolve())
    if isinstance(data['names'],list):data['names']=dict(enumerate(data['names']))
    data['nc']=len(data['names'])
    inputs=data['train']
    if isinstance(inputs,list):raise ValueError('This minimal entry accepts one image directory or one image-list TXT')
    train_path=Path(inputs)
    if not train_path.is_absolute():train_path=data_root/train_path
    cfg=yaml_load(Path(args.model));cfg['nc']=data['nc'];cfg['scale']='x'
    if cfg['backbone'][4]!=[-1,1,'SwinTransformer',[256,True]]:
        raise ValueError('主干网络第 5 个模块应为 SwinTransformer，重复次数为 1，参数为 [256, True]。')
    model=build_model(cfg,dev).train()
    model.args=get_cfg(overrides={'imgsz':args.imgsz,'batch':args.batch,'workers':0,'mosaic':0.0,'mixup':0.0,
        'degrees':0.0,'translate':0.0,'scale':0.0,'fliplr':0.0,'hsv_h':0.0,'hsv_s':0.0,'hsv_v':0.0,
        'cache':False,'fraction':1.0})
    criterion=ObjAuxDynamicLoss(model)
    optimizer=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=0.937,weight_decay=5e-4)
    begin=0
    if args.resume:
        old=load_checkpoint(args.resume)
        if old['config']!=cfg:raise ValueError('Resume model configuration differs')
        model.load_state_dict(old['model'],strict=True);optimizer.load_state_dict(old['optimizer'])
        begin=int(old['epoch'])+1
    ds=build_yolo_dataset(model.args,str(train_path),args.batch,data,mode='train')
    loader=build_dataloader(ds,args.batch,0,shuffle=False)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    st=model.model[4].block.attn.qkv.weight;head=model.model[-1].cv3[0][-1].weight
    st0=st.detach().clone();head0=head.detach().clone();sigma0=model.dynamic_weighting.log_sigma.detach().clone()
    report={'scope':'December 2026 Lobj auxiliary implementation; training and inference checks only',
        'engine_file':str(Path(ultralytics.__file__).resolve()),'engine_version':ultralytics.__version__,
        'samples':len(ds),'nc':data['nc'],'imgsz':args.imgsz,'batch':args.batch,'device':str(dev),
        'seed':args.seed,'resume_from':str(args.resume) if args.resume else None,'start_epoch':begin,
        'requested_additional_epochs':args.epochs,'max_batches_per_epoch':args.max_batches,'steps':[]}
    assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT/'vendor'), 'External engine was imported'
    start=time.time()
    with (out/'steps.jsonl').open('w',encoding='utf-8') as log:
        for epoch in range(begin,begin+args.epochs):
            for index,batch in enumerate(loader):
                if args.max_batches and index>=args.max_batches:break
                optimizer.zero_grad(set_to_none=True)
                batch={k:v.to(dev) if torch.is_tensor(v) else v for k,v in batch.items()}
                batch['img']=batch['img'].float()/255
                last_image=batch['img']
                loss,components=criterion(model(batch['img']),batch)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward()
                for p in (st,head,model.dynamic_weighting.log_sigma):
                    if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('Invalid gradients')
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.0)
                if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm')
                optimizer.step()
                row={'epoch':epoch+1,'batch':index+1,'total_loss':loss.item(),
                     'Lcls_Lbox_Lobj':components.cpu().tolist(),'foreground_anchors':criterion.foreground_count,
                     'obj_gradient_norm':criterion.obj_gradient_norm,
                     'sigma':model.dynamic_weighting.log_sigma.detach().exp().cpu().tolist()}
                log.write(json.dumps(row)+'\n');log.flush();report['steps'].append(row)
                print(json.dumps(row),flush=True)
            with (out/'last.pt').open('wb') as f:
                torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'optimizer':optimizer.state_dict(),'epoch':epoch,'config':cfg,'names':data['names'],
                    'scope':report['scope']},f)
    report.update({'swin_updated':not torch.equal(st0,st.detach()),'head_updated':not torch.equal(head0,head.detach()),
        'sigma_updated':not torch.equal(sigma0,model.dynamic_weighting.log_sigma.detach()),
        'elapsed_seconds':time.time()-start,'completed_epoch':epoch+1})
    if not all(report[k] for k in ('swin_updated','head_updated','sigma_updated')):
        raise RuntimeError('Training did not update every checked parameter group')
    saved=load_checkpoint(out/'last.pt');model.load_state_dict(saved['model'],strict=True)
    optimizer.load_state_dict(saved['optimizer']);report['strict_checkpoint_reload']=True
    model.eval()
    with torch.no_grad():prediction=model(last_image)[0]
    if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite inference')
    report.update({'prediction_shape':list(prediction.shape),'status':'passed'})
    write_json(out/'report.json',report)
    print('PASSED:',out/'report.json',flush=True)

def predict(args):
    import cv2
    import numpy as np
    dev=device_from(args.device);torch.set_num_threads(args.threads)
    ck=load_checkpoint(args.weights);model=build_model(ck['config'],dev).eval()
    model.load_state_dict(ck['model'],strict=True)
    src=Path(args.source);image=cv2.imdecode(np.fromfile(str(src),dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Cannot read source image')
    height,width=image.shape[:2];ratio=min(args.imgsz/height,args.imgsz/width)
    resized=cv2.resize(image,(round(width*ratio),round(height*ratio)))
    dy=(args.imgsz-resized.shape[0])/2;dx=(args.imgsz-resized.shape[1])/2
    top,left=round(dy-0.1),round(dx-0.1)
    canvas=cv2.copyMakeBorder(resized,top,args.imgsz-resized.shape[0]-top,left,
        args.imgsz-resized.shape[1]-left,cv2.BORDER_CONSTANT,value=(114,114,114))
    tensor=torch.from_numpy(np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1))).to(dev).float()[None]/255
    with torch.no_grad():pred=model(tensor)[0][0].transpose(0,1).cpu()
    scores,classes=pred[:,4:].max(1);keep=torch.where(scores>=args.conf)[0]
    keep=keep[scores[keep].argsort(descending=True)[:args.max_candidates]]
    xywh=pred[keep,:4];boxes=torch.cat((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2),1).contiguous()
    scores,classes=scores[keep].contiguous(),classes[keep].contiguous()
    if args.backend=='cpp':
        from paper_core.kmnms_native import NativeKMNMS
        result=NativeKMNMS()(boxes,scores,classes,args.clusters,args.iou)
    else:result=kmnms(boxes,scores,classes,args.clusters,args.iou)
    boxes,scores,classes=result;boxes[:,[0,2]]=(boxes[:,[0,2]]-left)/ratio;boxes[:,[1,3]]=(boxes[:,[1,3]]-top)/ratio
    boxes[:,[0,2]]=boxes[:,[0,2]].clamp(0,width);boxes[:,[1,3]]=boxes[:,[1,3]].clamp(0,height)
    write_json(args.output,{'backend':args.backend,'image_size':[width,height],'candidate_count':len(keep),
        'detections':[{'xyxy':b.tolist(),'score':float(s),'class':int(c)} for b,s,c in zip(boxes,scores,classes)]})
    print('SAVED:',args.output,'detections:',len(boxes))

def cli(mode):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='auto');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--imgsz',type=int,default=640)
    if mode=='train':
        p.add_argument('--model',default=str(ROOT/'configs/yolov8x_swin.yaml'))
        p.add_argument('--data',default=str(ROOT/'examples/data.yaml'))
        p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=1)
        p.add_argument('--lr',type=float,default=0.01);p.add_argument('--seed',type=int,default=20261207)
        p.add_argument('--max-batches',type=int,default=0);p.add_argument('--resume')
        p.add_argument('--output',default='runs/train_check')
    else:
        p.add_argument('--weights',required=True);p.add_argument('--source',required=True)
        p.add_argument('--conf',type=float,default=0.25);p.add_argument('--iou',type=float,default=0.2)
        p.add_argument('--clusters',type=int,default=8);p.add_argument('--max-candidates',type=int,default=400)
        p.add_argument('--backend',choices=['python','cpp'],default='python')
        p.add_argument('--output',default='runs/prediction.json')
    args=p.parse_args()
    if args.imgsz<32 or args.imgsz%32:raise ValueError('imgsz must be a positive multiple of 32')
    if mode=='train':
        if args.epochs<1 or args.batch<1 or args.max_batches<0:raise ValueError('Invalid training count')
        train(args)
    else:
        if not 0<=args.conf<=1 or not 0<=args.iou<=1 or args.clusters<1 or args.max_candidates<1:
            raise ValueError('Invalid postprocessing settings')
        predict(args)

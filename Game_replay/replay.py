"""Run in PyCharm for three examples, or see --help."""
import argparse
from renderer import Scene, SIZE
from signals import HERE, GROUPS, locate, mvc_table, read, np, pd, Path
from video import avi

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path)
    p.add_argument('--ids',nargs='+',default=['Sine_10','Pink_10','White_10'])
    p.add_argument('--set',type=int,choices=range(1,11),default=1)
    p.add_argument('--screen',type=float,default=60,help='MVC percentage at top of screen')
    p.add_argument('--window',type=float,default=4.5)
    p.add_argument('--snapshot',type=float,default=12)
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--format',choices=['avi','mp4','still'],default='avi')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    data=args.data or locate()
    table=mvc_table(data)
    if args.check:
        files=[data/'Valid Data'/person/'Grip data'/f'Training_{n}.csv' for person in table.index for n in range(1,11)]
        errors=[]
        for file in files:
            try: read(data,table,file.parents[1].name,int(file.stem.split('_')[-1]))
            except Exception as e: errors.append(f"{file}: {e}")
        print(len(files),'checked',len(errors),'errors',errors)
        if errors: raise SystemExit(1)
        return
    w,h=SIZE
    for person in args.ids:
        t,f,u,y,mvc,events=read(data,table,person,args.set)
        name=GROUPS[person.split('_')[0]]
        out=HERE/'output'/f'{name}_{person}_set{args.set}'
        out.mkdir(exist_ok=True,parents=True)
        events.to_csv(out/'events.csv',index=False)
        line=np.interp(t,u,y,left=np.nan,right=np.nan)
        pd.DataFrame(dict(time_s=t,force_kg=f,target_interpolated_kg=line,force_pctMVC=f*100/mvc,target_pctMVC=line*100/mvc)).to_csv(out/'signals.csv',index=False)
        frame=Scene((t,f,u,y,mvc,events),args.screen,args.window).frame
        frame(args.snapshot).save(out/'frame.png')
        count=round((t[-1]-t[0]+np.median(np.diff(t)))*args.fps)
        frames=(frame(t[0]+i/args.fps) for i in range(count))
        if args.format=='avi':
            avi(out/'replay.avi',frames,w,h,args.fps,count)
        elif args.format=='mp4':
            import imageio_ffmpeg as ff
            writer=ff.write_frames(str(out/'replay.mp4'),(w,h),fps=args.fps,codec='libx264',macro_block_size=1)
            writer.send(None)
            try:
                for im in frames: writer.send(im.tobytes())
            finally: writer.close()
        print(out.name,count,'frames',len(events),'target events')

if __name__=='__main__':
    main()


"""Stream Motion JPEG to AVI without external encoders."""
from struct import pack
from io import BytesIO

def chunk(tag,body):
    return tag+pack('<I',len(body))+body+b'\0'*(len(body)%2)

def avi(path,frames,w,h,fps,count):
    def header(size):
        main=pack('<14I',round(1e6/fps),size*fps,0,16,count,0,1,size,w,h,0,0,0,0)
        stream=pack('<4s4sIHH8I4h',b'vids',b'MJPG',0,0,0,0,1,fps,0,count,size,0xffffffff,0,0,0,w,h)
        fmt=pack('<IiiHH4sIiiii',40,w,h,1,24,b'MJPG',w*h*3,0,0,0,0)
        return chunk(b'LIST',b'hdrl'+chunk(b'avih',main)+chunk(b'LIST',b'strl'+chunk(b'strh',stream)+chunk(b'strf',fmt)))
    with path.open('wb') as f:
        f.write(b'RIFF0000AVI '+header(0)+b'LIST0000movi')
        start=f.tell()-4
        index=[]
        largest=0
        for frame in frames:
            buf=BytesIO()
            frame.save(buf,'JPEG',quality=90)
            data=buf.getvalue()
            largest=max(largest,len(data))
            index.append(pack('<4sIII',b'00dc',16,f.tell()-start,len(data)))
            f.write(chunk(b'00dc',data))
        assert len(index)==count
        end=f.tell()
        f.write(chunk(b'idx1',b''.join(index)))
        size=f.tell()
        f.seek(4)
        f.write(pack('<I',size-8)+b'AVI '+header(largest))
        f.seek(start-4)
        f.write(pack('<I',end-start))


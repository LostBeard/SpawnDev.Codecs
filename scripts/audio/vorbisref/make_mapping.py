# mapping0.c with libvorbis's own outputs of every stage (they are there, under #if 0) and the posts
import re
s = open("../libvorbis-1.3.7/lib/mapping0.c", encoding="latin-1").read().replace("\r\n", "\n")
at = s.index("static int mapping0_forward"); head, body = s[:at], s[at:]
end = body.index("static int mapping0_inverse"); tail = body[end:]; body = body[:end]
blocks = re.split(r"(#if 0\n.*?#endif\n)", body, flags=re.S); n = 0
for k, b in enumerate(blocks):
    if b.startswith("#if 0") and "_analysis_output(" in b and "aotuv" not in b:
        b = b.replace("#if 0\n", "#if 1\n").replace("float work[n/2];", "float *work=alloca(n/2*sizeof(*work));"); n += 1
        blocks[k] = b
    elif b.startswith("#if 0") and "seq++" in b: blocks[k] = b.replace("#if 0\n", "#if 1\n"); n += 1
body = "".join(blocks).replace("seq", "vref_seq").replace("vref_seqence", "sequence")
mark = "  vbi->ampmax=global_ampmax;\n"
assert body.count(mark) == 1
body = body.replace(mark, mark + '''
  for(i=0;i<vi->channels;i++)
    for(k=0;k<PACKETBLOBS;k++)
      if(floor_posts[i][k]){ char buf[16]; sprintf(buf,"posts%d_%d",i,k); vref_ints(buf,vref_seq,floor_posts[i][k],((vorbis_look_floor1 *)b->flr[info->floorsubmap[info->chmuxlist[i]]])->posts); }
  _analysis_output("ampmax",vref_seq,&vbi->ampmax,1,0,0,0);
  { int flags[4]; flags[0]=vb->lW; flags[1]=vb->W; flags[2]=vb->nW; flags[3]=blocktype; vref_ints("block",vref_seq,flags,4); }
''')
table = re.search(r"static float FLOOR1_fromdB_LOOKUP\[256\]=\{.*?\};", head, re.S).group(0)
open("mapping0_taps.c", "w", encoding="latin-1", newline="\n").write(head + "\nlong vref_seq=0;\nstatic ogg_int64_t total=0;\n" + table + "\n" + body + tail)
print(n, "outputs on")

/* Render declarative SVG and locate semantic IDs from actual rasterized ink. */
const fs = require('node:fs');
const { Resvg } = require('@resvg/resvg-js');
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const fonts = ['/System/Library/Fonts/HelveticaNeue.ttc','/System/Library/Fonts/Supplemental/Arial.ttf','/System/Library/Fonts/Supplemental/Arial Unicode.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'].filter(fs.existsSync);
const options = { font: { loadSystemFonts: !fonts.length, fontFiles: fonts, defaultFontFamily: 'Arial' }, fitTo: { mode: 'width', value: 1000 } };
function render(svg, png) {
  const tree = new Resvg(svg, options);
  if (tree.imagesToResolve().length) throw new Error('External images are not allowed in lesson SVG.');
  const rendered = tree.render(), pixels = rendered.pixels;
  const w = rendered.width, h = rendered.height;
  let left=w, top=h, right=-1, bottom=-1;
  for (let y=0;y<h;y++) for (let x=0;x<w;x++) if (pixels[(y*w+x)*4+3]>24) {
    left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y);
  }
  if (right<left) return { empty: true };
  const cx=(left+right)/2, cy=(top+bottom)/2;
  let distance=Infinity, focus=[cx,cy];
  for(let y=top;y<=bottom;y++) for(let x=left;x<=right;x++) if(pixels[(y*w+x)*4+3]>80) {
    const d=(x-cx)**2+(y-cy)**2;
    if(d<distance){distance=d;focus=[x,y];}
  }
  return {bounds:[left,top,right+1,bottom+1],focus,png:png?rendered.asPng().toString('base64'):undefined};
}
function fitTransform(svg) {
  const b=new Resvg(svg,options).getBBox();
  if(!b || (b.x>=0 && b.y>=0 && b.x+b.width<=1000 && b.y+b.height<=500))return null;
  const scale=Math.min(960/b.width,460/b.height);
  return `translate(${(1000-b.width*scale)/2} ${(500-b.height*scale)/2}) scale(${scale}) translate(${-b.x} ${-b.y})`;
}
function wrapped(svg,matrix){return matrix?svg.replace(/(<svg\b[^>]*>)/,'$1<g transform="'+matrix+'">').replace(/<\/svg>\s*$/,'</g></svg>'):svg;}
function layoutLabels() {
  const transform=fitTransform(request.svg);
  const geometry=new Resvg(wrapped(request.geometry,transform),options).render();
  const pixels=geometry.pixels,w=geometry.width,h=geometry.height,stride=w+1;
  const sums=new Uint32Array((w+1)*(h+1));
  for(let y=0;y<h;y++){let row=0;for(let x=0;x<w;x++){row+=pixels[(y*w+x)*4+3]>40?1:0;sums[(y+1)*stride+x+1]=sums[y*stride+x+1]+row;}}
  function ink(box){const x0=Math.max(0,Math.floor(box[0])),y0=Math.max(0,Math.floor(box[1])),x1=Math.min(w,Math.ceil(box[2])),y1=Math.min(h,Math.ceil(box[3]));return sums[y1*stride+x1]-sums[y0*stride+x1]-sums[y1*stride+x0]+sums[y0*stride+x0];}
  function intersects(a,b){return a[0]<b[2]&&a[2]>b[0]&&a[1]<b[3]&&a[3]>b[1];}
  const labels=request.labels.map(label=>{const b=new Resvg(wrapped(label.svg,transform),options).getBBox();return b&&b.width>0&&b.height>0?{id:label.id,box:[b.x-5,b.y-5,b.x+b.width+5,b.y+b.height+5]}:null;}).filter(Boolean);
  const placed=[],moves=[],issues=[];
  const directions=[[0,-1],[0,1],[-1,0],[1,0],[-.707,-.707],[.707,-.707],[-.707,.707],[.707,.707]];
  for(let i=0;i<labels.length;i++){
    const label=labels[i],blockers=placed.concat(labels.slice(i+1).map(l=>l.box));
    const candidates=[[0,0]];
    for(const radius of [8,16,24,32,40,48,64,80,104,136,176])for(const [x,y] of directions)candidates.push([x*radius,y*radius]);
    let best=null;
    for(const [dx,dy] of candidates){
      const box=[label.box[0]+dx,label.box[1]+dy,label.box[2]+dx,label.box[3]+dy];
      if(box[0]<4||box[1]<4||box[2]>996||box[3]>496)continue;
      const collisions=ink(box),other=blockers.reduce((n,b)=>n+(intersects(box,b)?1:0),0);
      const score=other*1e9+collisions*1e6+dx*dx+dy*dy+(dx?1:0);
      if(!best||score<best.score)best={dx,dy,box,score,collisions,other};
      if(score===0)break;
    }
    if(!best){placed.push(label.box);issues.push(`Label ${label.id} is larger than the available drawing area.`);continue;}
    placed.push(best.box);moves.push({id:label.id,dx:best.dx,dy:best.dy});
    if(best.collisions||best.other)issues.push(`Label ${label.id} remains crowded after placement.`);
  }
  return {transform,moves,issues};
}
if(request.mode==='layout'){
  process.stdout.write(JSON.stringify(layoutLabels()));
}else{
  const matrix=fitTransform(request.svg);
  const full=render(wrapped(request.svg,matrix),true);
  const targets=request.targets.map(t=>({id:t.id,...render(wrapped(t.svg,matrix),false)}));
  process.stdout.write(JSON.stringify({full,targets}));
}

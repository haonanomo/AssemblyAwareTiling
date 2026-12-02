/* One shared WebGL renderer: dozens of independently rotatable models without
   exceeding browsers' WebGL context limits. Local assets also work over file://. */
(() => {
  const data=window.SHOWCASE, morph=window.MORPH, views=[];
  if (!data || !morph || !window.THREE) return;
  let renderer;
  try { renderer=new THREE.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true}); }
  catch (_) { return; } // Source figure remains available if WebGL is disabled.
  renderer.setClearColor(0xffffff);
  renderer.setPixelRatio(1);
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.15;
  const scene=new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff,0x969eaf,1.8));
  const key=new THREE.DirectionalLight(0xffffff,2.5);
  key.position.set(-20,35,40);key.castShadow=true;key.shadow.mapSize.set(1024,1024);
  Object.assign(key.shadow.camera,{left:-30,right:30,top:35,bottom:-25,near:1,far:100});
  key.shadow.normalBias=.035;key.shadow.bias=-.0001;scene.add(key);
  const fill=new THREE.DirectionalLight(0xdbe9ff,.6);fill.position.set(20,12,-25);scene.add(fill);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(160,160),new THREE.ShadowMaterial({opacity:.13}));
  floor.rotation.x=-Math.PI/2;floor.position.y=-.07;floor.receiveShadow=true;scene.add(floor);
  const camera=new THREE.OrthographicCamera(-10,10,10,-10,.1,180);
  const outline=new THREE.LineBasicMaterial({color:0x536175,transparent:true,opacity:.33});
  const shape=poly=>{
    const s=new THREE.Shape(poly.outer.map(p=>new THREE.Vector2(...p)));
    for(const h of poly.holes)s.holes.push(new THREE.Path(h.map(p=>new THREE.Vector2(...p))));
    return s;
  };
  function makeModel(d,preserveCoordinates=false) {
    const g=new THREE.Group();
    for(const p of d.pieces){
      const geo=new THREE.ExtrudeGeometry(p.shape.map(shape),{depth:.95,steps:1,bevelEnabled:true,bevelSize:.025,bevelThickness:.025,bevelSegments:1,curveSegments:1});
      geo.translate(0,0,-.475);
      const color=new THREE.Color(p.color);
      const mesh=new THREE.Mesh(geo,[new THREE.MeshStandardMaterial({color,roughness:.65}),new THREE.MeshStandardMaterial({color:color.clone().multiplyScalar(.8),roughness:.8})]);
      mesh.castShadow=true;mesh.receiveShadow=true;
      mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo,40),outline));g.add(mesh);
    }
    const box=new THREE.Box3().setFromObject(g),center=box.getCenter(new THREE.Vector3());
    if(!preserveCoordinates)for(const p of g.children){p.position.x-=center.x;p.position.y-=box.min.y;}
    g.userData.size=box.getSize(new THREE.Vector3());
    return g;
  }
  function render(v) {
    if (!v.canvas.isConnected) return;
    const width=v.canvas.clientWidth,height=v.canvas.clientHeight;
    if(!width||!height)return;
    const ratio=Math.min(devicePixelRatio||1,2),w=Math.round(width*ratio),h=Math.round(height*ratio);
    if(v.canvas.width!==w||v.canvas.height!==h){v.canvas.width=w;v.canvas.height=h;}
    renderer.setSize(w,h,false);
    const sz=v.group.userData.size;
    const framing=v.animated?v.framing:null;
    const extent=framing?Math.max(framing.height*1.22,framing.width*h/w*1.18):Math.max(sz.y*1.25,(sz.x+2)*h/w*1.2);
    const hh=extent/2,hw=hh*w/h;
    Object.assign(camera,{left:-hw,right:hw,top:hh,bottom:-hh});
    const target=new THREE.Vector3(0,framing?framing.height*.48:sz.y*.48,0);
    camera.position.copy(target).add(new THREE.Vector3(55*Math.sin(v.yaw)*Math.cos(v.pitch),55*Math.sin(v.pitch),55*Math.cos(v.yaw)*Math.cos(v.pitch)));
    camera.lookAt(target);camera.updateProjectionMatrix();
    scene.add(v.group);renderer.render(scene,camera);scene.remove(v.group);
    v.ctx.clearRect(0,0,w,h);v.ctx.drawImage(renderer.domElement,0,0,w,h);
    v.canvas.dataset.rendered='true';
  }
  function addView(parent,d,animated=false){
    const canvas=document.createElement('canvas');canvas.className='model-view';
    canvas.tabIndex=0;canvas.role='img';canvas.setAttribute('aria-label',d.name+'. Drag or use arrow keys to rotate; Home resets the view.');
    const v={canvas,ctx:canvas.getContext('2d'),group:makeModel(d,animated),yaw:-.28,pitch:.16,animated,visible:false};
    parent.append(canvas);views.push(v);
    let drag;
    canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,id:e.pointerId};canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{
      if(!drag||drag.id!==e.pointerId)return;
      v.yaw+=(e.clientX-drag.x)*.008;v.pitch=Math.max(-.65,Math.min(.65,v.pitch+(e.clientY-drag.y)*.006));
      drag={x:e.clientX,y:e.clientY,id:e.pointerId};render(v);
    });
    canvas.addEventListener('lostpointercapture',()=>drag=null);
    canvas.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key))return;
      e.preventDefault();
      if(e.key==='Home'){v.yaw=-.28;v.pitch=.16;}
      else {v.yaw+=({ArrowLeft:-.12,ArrowRight:.12}[e.key]||0);v.pitch=Math.max(-.65,Math.min(.65,v.pitch+({ArrowUp:.1,ArrowDown:-.1}[e.key]||0)));}
      render(v);
    });
    return v;
  }
  const gallery=document.querySelector('#model-gallery');
  for(const d of data.gallery){const cell=document.createElement('div');cell.className='gallery-cell';gallery.append(cell);addView(cell,d);}
  function caption(text){const el=document.createElement('div');el.className='comparison-label';el.textContent=text;return el;}
  function selectPanel(buttons,panels,index){
    if(buttons[index].getAttribute('aria-pressed')==='true')return;
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    panels.forEach((p,i)=>p.hidden=i!==index);
    // Render immediately on selection, including panels previously outside the viewport.
    for(const v of views)if(panels[index].contains(v.canvas))render(v);
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches){
      panels[index].getAnimations().forEach(a=>a.cancel());
      panels[index].animate([{opacity:0,transform:'translateY(5px)'},{opacity:1,transform:'translateY(0)'}],{duration:280,easing:'cubic-bezier(.2,.7,.2,1)'});
    }
  }
  const seedButtons=[],seedPanels=[];
  for(let col=0;col<3;col++){
    const button=document.createElement('button');button.type='button';button.className='shape-choice';
    const d=data.seeds[col];button.title=d.target;button.setAttribute('aria-label',d.target);
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    const polys=d.silhouette,pts=polys.flatMap(p=>p.outer),xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    svg.setAttribute('viewBox',`${Math.min(...xs)-1} ${-Math.max(...ys)-1} ${Math.max(...xs)-Math.min(...xs)+2} ${Math.max(...ys)-Math.min(...ys)+2}`);svg.setAttribute('aria-hidden','true');
    for(const poly of polys){const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',[poly.outer,...poly.holes].map(r=>'M'+r.map(([x,y])=>`${x},${-y}`).join('L')+'Z').join(''));path.setAttribute('fill-rule','evenodd');svg.append(path);}button.append(svg);
    button.setAttribute('aria-pressed',String(col===0));document.querySelector('#seed-targets').append(button);seedButtons.push(button);
    const panel=document.createElement('div');panel.className='seed-panel';panel.hidden=col!==0;document.querySelector('#seeds-grid').append(panel);seedPanels.push(panel);
    for(let row=0;row<3;row++){
      const card=document.createElement('div');card.className='seed-card';panel.append(card);
      addView(card,data.seeds[row*3+col]);card.append(caption('Seed '+(row+1)));
    }
    button.addEventListener('click',()=>selectPanel(seedButtons,seedPanels,col));
  }
  const inventoryButtons=[],inventoryPanels=[];
  for(let row=0;row<3;row++){
    const button=document.createElement('button');button.type='button';button.className='inventory-option shape-choice';button.setAttribute('aria-label','Use inventory '+(row+1));button.setAttribute('aria-pressed',String(row===0));
    document.querySelector('#inventory-options').append(button);inventoryButtons.push(button);
    const v=addView(button,data.kits[row]);v.canvas.tabIndex=-1;v.canvas.setAttribute('aria-hidden','true');v.canvas.style.pointerEvents='none';

    const panel=document.createElement('div');panel.className='inventory-panel';panel.hidden=row!==0;document.querySelector('#inventories-grid').append(panel);inventoryPanels.push(panel);
    for(const d of data.inventories.slice(row*3,row*3+3)){
      const card=document.createElement('div');panel.append(card);addView(card,d);card.append(caption(d.target));
    }
    button.addEventListener('click',()=>selectPanel(inventoryButtons,inventoryPanels,row));
  }
  const tiling=addView(document.querySelector('#tiling-stage'),{name:'Polyomino tiling',pieces:morph.pieces},true);
  const segment=morph.segmentSeconds,duration=segment*morph.states.length,reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let playing=false,time=0,last=performance.now(),active=-1,transition=null,restingLoose=true;
  const targetHost=document.querySelector('#tiling-targets'),buttons=[];
  for(const [index,state] of morph.states.entries()){
    const button=document.createElement('button');button.type='button';button.className='shape-choice';button.title=state.name;
    button.setAttribute('aria-label','Show '+state.name);button.setAttribute('aria-pressed','false');
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox',`${-state.width/2-1} ${-state.height-1} ${state.width+2} ${state.height+2}`);
    svg.setAttribute('aria-hidden','true');
    for(const poly of state.silhouette){
      const path=document.createElementNS('http://www.w3.org/2000/svg','path');
      path.setAttribute('d',[poly.outer,...poly.holes].map(r=>'M'+r.map(([x,y])=>`${x},${-y}`).join('L')+'Z').join(''));
      path.setAttribute('fill-rule','evenodd');svg.append(path);
    }
    button.append(svg);targetHost.append(button);buttons.push(button);
    button.addEventListener('click',()=>selectTarget(index));
  }
  const smooth=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t);};
  const mix=(a,b,t)=>a+(b-a)*t;

  function tray(){
    const counts=tiling.canvas.clientWidth<550?[4,4,3,3]:[7,7],poses=[];
    counts.forEach((count,row)=>{for(let col=0;col<count;col++)poses.push([(col-(count-1)/2)*5.5,(counts.length-1-row)*5.7+2.6,0]);});
    return {poses,width:Math.max(...counts)*5.5+1,height:counts.length*5.7+.5};
  }
  function renderTray(){
    const loose=tray();
    tiling.group.children.forEach((mesh,i)=>{mesh.position.set(loose.poses[i][0],loose.poses[i][1],0);mesh.rotation.z=0;});
    tiling.framing={width:loose.width+1,height:loose.height+1};markTarget(-1);render(tiling);
  }
  function animate(t){
    const cycle=t>=0?t%duration:((t%duration)+duration)%duration;
    const index=Math.floor((cycle+1e-8)/segment)%morph.states.length,phase=Math.max(0,cycle-index*segment);
    const current=morph.states[index],next=morph.states[(index+1)%morph.states.length],loose=tray();
    let from=current,to=current,start=0;
    if(phase>=2.3&&phase<4.5){to=loose;start=2.3;}
    else if(phase>=4.5){from=loose;to=next;start=4.5;}
    // Same mesh, identity, color and dimensions throughout; only rigid transforms change.
    tiling.group.children.forEach((mesh,i)=>{
      const q=from===to?0:smooth((phase-start-i*.025)/1.3);
      const a=from.poses[i],b=to.poses[i],turn=Math.atan2(Math.sin(b[2]-a[2]),Math.cos(b[2]-a[2]));
      mesh.position.set(mix(a[0],b[0],q),mix(a[1],b[1],q),Math.sin(Math.PI*q)*1.6);
      mesh.rotation.z=a[2]+turn*q;
    });
    const wide={width:Math.max(current.width,next.width,loose.width)+1,height:Math.max(current.height,next.height,loose.height)+1};
    let framing;
    if(phase<2.3){const q=smooth((phase-1.65)/.65);framing={width:mix(current.width+2,wide.width,q),height:mix(current.height+1,wide.height,q)};}
    else if(phase<6.2)framing=wide;
    else {const q=smooth((phase-6.2)/.7);framing={width:mix(wide.width,next.width+2,q),height:mix(wide.height,next.height+1,q)};}
    tiling.framing=framing;
    const selected=phase>=6.2?(index+1)%morph.states.length:index;
    if(active!==selected){active=selected;buttons.forEach((button,i)=>button.setAttribute('aria-pressed',String(i===selected)));}
    render(tiling);
  }
  function markTarget(index){
    active=index;buttons.forEach((button,i)=>button.setAttribute('aria-pressed',String(i===index)));
  }
  function selectTarget(index){
    if(reduced.matches){restingLoose=false;transition=null;time=index*segment;playing=false;animate(time);return;}
    const target=morph.states[index];
    const source=tiling.group.children.map(mesh=>[mesh.position.x,mesh.position.y,mesh.rotation.z,mesh.position.z]);
    const alreadyThere=source.every((a,i)=>{const b=target.poses[i];return Math.hypot(a[0]-b[0],a[1]-b[1],a[3])<1e-5 && Math.abs(Math.sin((a[2]-b[2])/2))<1e-5;});
    if(alreadyThere){transition=null;time=index*segment;playing=false;animate(time);return;}
    // Snapshot the visible rigid poses, including when another transition is in flight.
    transition={index,source,sourceFrame:{...tiling.framing},elapsed:0,duration:restingLoose?2.5:4.5,fromLoose:restingLoose};
    restingLoose=false;
    playing=true;markTarget(index);animateTransition();
  }
  function animateTransition(){
    const job=transition;if(!job)return;
    const t=job.elapsed,target=morph.states[job.index],loose=tray();
    const wide={width:Math.max(job.sourceFrame.width,target.width+2,loose.width+1),height:Math.max(job.sourceFrame.height,target.height+1,loose.height+1)};
    tiling.group.children.forEach((mesh,i)=>{
      const assembling=job.fromLoose||t>=2.1;
      const a=job.fromLoose?job.source[i]:(assembling?loose.poses[i]:job.source[i]),b=assembling?target.poses[i]:loose.poses[i];
      const q=smooth((t-(job.fromLoose?.15:(assembling?2.1:.2))-i*.025)/1.3);
      const turn=Math.atan2(Math.sin(b[2]-a[2]),Math.cos(b[2]-a[2]));
      mesh.position.set(mix(a[0],b[0],q),mix(a[1],b[1],q),mix(a[3]||0,0,q)+Math.sin(Math.PI*q)*1.6);
      mesh.rotation.z=a[2]+turn*q;
    });
    const frameA=job.fromLoose?job.sourceFrame:(t<.6?job.sourceFrame:wide),frameB=!job.fromLoose&&t<.6?wide:{width:target.width+2,height:target.height+1};
    const q=job.fromLoose?smooth((t-1.8)/.7):(t<.6?smooth(t/.6):smooth((t-3.8)/.7));
    tiling.framing={width:mix(frameA.width,frameB.width,q),height:mix(frameA.height,frameB.height,q)};
    render(tiling);
    if(t>=job.duration){transition=null;time=job.index*segment;playing=false;animate(time);}
  }
  function showFrame(){if(restingLoose){renderTray();return;}if(transition)animateTransition();else animate(time);}
  reduced.addEventListener('change',e=>{if(e.matches){if(restingLoose){renderTray();return;}playing=false;time=transition?transition.index*segment:Math.floor(time/segment)*segment;transition=null;animate(time);}});
  const observer=new IntersectionObserver(entries=>{
    for(const entry of entries){const v=views.find(v=>v.canvas===entry.target);v.visible=entry.isIntersecting;if(v.visible){if(v.animated)showFrame();else render(v);}}
  },{rootMargin:'120px'});
  for(const v of views)observer.observe(v.canvas);
  const resize=new ResizeObserver(()=>{for(const v of views)if(v.visible){if(v.animated)showFrame();else render(v);}});
  resize.observe(document.querySelector('main'));
  function tick(now){
    const delta=Math.min(.1,(now-last)/1000);last=now;
    if(playing&&tiling.visible&&!document.hidden){
      if(transition){transition.elapsed=Math.min(transition.duration,transition.elapsed+delta);animateTransition();}
      else{time=(time+delta)%duration;animate(time);}

    }
    requestAnimationFrame(tick);
  }
  renderTray();requestAnimationFrame(tick);
  document.documentElement.classList.add('showcase-ready');
  window.showcaseQA={views,render,animate,get transition(){return transition;},get restingLoose(){return restingLoose;},setTime(t){restingLoose=false;transition=null;time=t;playing=false;animate(t);}};
})();

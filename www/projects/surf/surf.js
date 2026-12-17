// Adapted from Liuyuan Jiang's SURF demos (liuyuan-research-site, c23e057b).
// Use a classic script so the numerical models work over file:// as well as HTTP.
(() => {
'use strict';

// Keep anchors and keyboard focus clear of both bars, including when links wrap.
function trackBarHeight(selector, property) {
  const bar = document.querySelector(selector);
  const update = () => document.documentElement.style.setProperty(property, bar.offsetHeight + 'px');
  update();
  new ResizeObserver(update).observe(bar);
}
trackBarHeight('.actions', '--actions-height');
trackBarHeight('.sections', '--sections-height');
trackBarHeight('.site-footer', '--footer-height');

const scalar = (() => {
// Appendix F.1 quadratics, evaluated in the paper's raw objective coordinates.
const resolution=2048;
const optimum=w=>3*w/(1+2*w);
const objectives=x=>[1.5*(x-1)**2,.5*x*x];
const speed=w=>{const x=optimum(w);return Math.hypot(3*(x-1),x)*3/(1+2*w)**2;};
function interpolateGrid(values,w){const r=Math.max(0,Math.min(1,w))*(values.length-1),i=Math.min(values.length-2,Math.floor(r));return values[i]+(r-i)*(values[i+1]-values[i]);}
function inverseGrid(values,q){if(q<=0)return 0;if(q>=1)return 1;let a=0,b=values.length-1;while(b-a>1){const m=(a+b)>>1;if(values[m]<q)a=m;else b=m;}return (a+(q-values[a])/(values[b]-values[a]))/(values.length-1);}
const arc=(()=>{const a=new Float64Array(resolution+1);for(let i=1;i<=resolution;i++)a[i]=a[i-1]+(speed((i-1)/resolution)+speed(i/resolution))/(2*resolution);return a;})();
const totalLength=arc[resolution];
const trueCDF=Float64Array.from(arc,x=>x/totalLength);
const phi=w=>interpolateGrid(trueCDF,w);
const inversePhi=q=>inverseGrid(trueCDF,q);
function pchip(xs,ys){
 const n=xs.length,h=xs.slice(1).map((x,i)=>x-xs[i]),delta=h.map((x,i)=>(ys[i+1]-ys[i])/x),d=new Array(n);
 const edge=(h0,h1,a,b)=>{let v=((2*h0+h1)*a-h0*b)/(h0+h1);if(v*a<=0)v=0;else if(a*b<=0&&Math.abs(v)>3*Math.abs(a))v=3*a;return v;};
 d[0]=edge(h[0],h[1],delta[0],delta[1]);d[n-1]=edge(h[n-2],h[n-3],delta[n-2],delta[n-3]);
 for(let i=1;i<n-1;i++){if(delta[i-1]*delta[i]<=0)d[i]=0;else {const a=2*h[i]+h[i-1],b=h[i]+2*h[i-1];d[i]=(a+b)/(a/delta[i-1]+b/delta[i]);}}
 return w=>{if(w<=xs[0])return ys[0];if(w>=xs[n-1])return ys[n-1];let a=0,b=n-1;while(b-a>1){let m=(a+b)>>1;if(xs[m]<=w)a=m;else b=m;}const t=(w-xs[a])/h[a];return (2*t**3-3*t*t+1)*ys[a]+(t**3-2*t*t+t)*h[a]*d[a]+(-2*t**3+3*t*t)*ys[a+1]+(t**3-t*t)*h[a]*d[a+1];};
}

return {optimum, objectives, speed, phi, inversePhi, totalLength, resolution, interpolateGrid, inverseGrid, pchip};
})();

const refinement = (() => {
// An illustrative symmetric quadratic, using the paper's decision variable u.
// Both losses range from 0 to 1 along the exact Pareto front.
const {resolution, interpolateGrid, inverseGrid, pchip} = scalar;
const optimum = w => [4*(1-w)/(4-3*w), (1-w)/(1+3*w)];
const objectives = ([u1,u2]) => [(u1*u1+4*u2*u2)/5, (4*(1-u1)**2+(1-u2)**2)/5];
function speed(w) {
  const [u1,u2] = optimum(w), d1 = -4/(4-3*w)**2, d2 = -4/(1+3*w)**2;
  return Math.hypot((2*u1*d1+8*u2*d2)/5, (-8*(1-u1)*d1-2*(1-u2)*d2)/5);
}
const arc = (() => {
  const values = new Float64Array(resolution+1);
  for(let i=1;i<=resolution;i++) values[i] = values[i-1]+(speed((i-1)/resolution)+speed(i/resolution))/(2*resolution);
  return values;
})();
const totalLength = arc[resolution];
const trueCDF = Float64Array.from(arc, value => value/totalLength);
const phi = w => interpolateGrid(trueCDF,w);
const inversePhi = q => inverseGrid(trueCDF,q);
const cv = values => {
  const mean = values.reduce((a,b)=>a+b,0)/values.length;
  return Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length)/mean;
};
const initialDecision = Object.freeze([0,1]);
function runSURF(N=12,K=1,rounds=20,alpha=.5) {
  let cdf = Float64Array.from({length:resolution+1},(_,i)=>i/resolution);
  let states = Array.from({length:N+1},()=>[...initialDecision]);
  const history = [];
  // Frame zero is untrained. Each solved frame records the CDF used for its weights,
  // then reconstructs the map for the next frame.
  for(let t=0;t<=rounds;t++) {
    const weights = Array.from({length:N+1},(_,n)=>inverseGrid(cdf,n/N));
    if(t>0) states = states.map(([u1,u2],n)=>{
      const w = weights[n];
      if(K===Infinity) return optimum(w);
      // Gradient descent on w h_1 + (1-w) h_2, with step size 5/8.
      for(let k=0;k<K;k++) {
        u1 -= ((4-3*w)*u1-4*(1-w))/4;
        u2 -= ((1+3*w)*u2-(1-w))/4;
      }
      return [u1,u2];
    });
    const points = states.map(objectives);
    const lengths = points.slice(1).map((z,n)=>Math.hypot(z[0]-points[n][0],z[1]-points[n][1]));
    const cumulative = [0];
    lengths.forEach(d=>cumulative.push(cumulative.at(-1)+d));
    const total = cumulative.at(-1);
    const cdfError = Math.max(...cdf.map((value,i)=>Math.abs(value-trueCDF[i])));
    const innerError = Math.max(...states.map((u,n)=>{const exact=optimum(weights[n]);return Math.hypot(u[0]-exact[0],u[1]-exact[1]);}));
    history.push({t,weights,states:states.map(u=>[...u]),points,cdf:new Float64Array(cdf),cdfError,innerError,spacingCV:total>1e-14?cv(lengths):null});
    if(t>0 && total>1e-14) {
      const reconstructed = pchip(weights,cumulative.map(value=>value/total));
      cdf = Float64Array.from(cdf,(value,i)=>(1-alpha)*value+alpha*reconstructed(i/resolution));
      cdf[0]=0; cdf[resolution]=1;
    }
  }
  return history;
}

return {optimum, objectives, phi, inversePhi, runSURF};
})();

const {optimum, objectives, speed, phi, inversePhi, totalLength, interpolateGrid} = scalar;
const {optimum: refineOptimum, objectives: refineObjectives, phi: refinePhi, inversePhi: refineInversePhi, runSURF} = refinement;

// Only the sampled x coordinates are needed for plotting. The full experiment
// settings and results are linked in the article (assets/quadratic-baselines.json).
const baselines = [
  {"p":1,"N":9,"methods":{"nsga3":{"x":[5.551115123125783e-17,0.26119156187044,0.34842487788554566,0.41415659353160045,0.47207265915752006,0.5278951770782956,0.5857501683937458,0.6516937979694126,0.738730001379138,1]},"umod":{"x":[0.009807531214770238,0.1920505756535579,0.2950219065806099,0.3846292039326259,0.45834965896958746,0.5323956965457606,0.6101131386418721,0.7022082578988529,0.8162605577618257,0.9901088895448852]},"ols":{"x":[0,0.0625,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1]}}},
  {"p":1,"N":15,"methods":{"nsga3":{"x":[0,0.2111222952686202,0.2817068196371632,0.33348849857273294,0.37626747560503293,0.41432455047834205,0.4495388484423599,0.48341726387560385,0.5167974769910654,0.5506195845974954,0.5859178404235503,0.6238080309915836,0.6667510499885304,0.7183036885181548,0.789151160338481,1]},"umod":{"x":[0.009656769353614814,0.1528783995169827,0.24056548983214934,0.3044019416902036,0.354846166114686,0.4035373739635718,0.44303091465607125,0.479159445161352,0.5238213827048734,0.5707555495938982,0.6164640252694269,0.6620802390755034,0.7095023575900334,0.7668808875266885,0.8312889919578869,0.9906341576707807]},"ols":{"x":[0,0.0625,0.125,0.1875,0.25,0.3125,0.375,0.4375,0.5,0.5625,0.625,0.6875,0.75,0.8125,0.875,1]}}},
  {"p":1,"N":31,"methods":{"nsga3":{"x":[0,0.15449645731678516,0.20812977146371975,0.24673598559100055,0.27811518139424873,0.30501875047610194,0.3289102507321314,0.3508571746629248,0.37116714666360195,0.39027809513519107,0.4085122222869795,0.42603340129764555,0.44304364301015264,0.4596416573905867,0.4759157797765122,0.4921277736118224,0.5082868472797981,0.5244697635204685,0.540809300135181,0.5573491170074473,0.5744127269536066,0.5918251718753559,0.6101382299522657,0.6292924165768017,0.6495401582202593,0.6713561895754174,0.695391162931359,0.7221736355428695,0.753549361926925,0.7920529068489108,0.8456480053983003,1]},"umod":{"x":[0.009790031561727253,0.15431130491245515,0.2058846202286343,0.2387353490460805,0.2649173411857529,0.28770251920468726,0.31593439758338426,0.3386258372327619,0.3608375021048083,0.38274566069672233,0.4019193388990909,0.41934173014039156,0.4363675499737849,0.4514181247908644,0.46912655718499696,0.4854826847576173,0.5049814626968009,0.5249526615029957,0.5455808048799563,0.5666760961567401,0.5854463707679707,0.6065337071258033,0.6258527279893294,0.6457613633515326,0.6656762155119951,0.6860895869161392,0.7085272703760301,0.7319857354736898,0.7584117671173962,0.7920722990744796,0.8456821176617098,0.9902454231511715]},"ols":{"x":[0,0.03125,0.0625,0.09375,0.125,0.15625,0.1875,0.21875,0.25,0.28125,0.3125,0.34375,0.375,0.40625,0.4375,0.46875,0.5,0.53125,0.5625,0.59375,0.625,0.65625,0.6875,0.71875,0.75,0.78125,0.8125,0.84375,0.875,0.90625,0.9375,1]}}},
  {"p":4,"N":9,"methods":{"nsga3":{"x":[0,0.2637581015294883,0.35128869896602477,0.4174603946015675,0.4754348720649634,0.5312040310395783,0.5889891432678516,0.6549174092178479,0.7411960858904327,1]},"umod":{"x":[0.01390030693997621,0.20840793498517035,0.3370673616148464,0.43130760830148474,0.5106853718362834,0.5797928472229958,0.6550637341498927,0.7340998464450399,0.8285427769749443,0.9931309379180824]},"ols":{"x":[0,0.125,0.25,0.375,0.5,0.625,0.7499999999999999,0.8749999999999999,0.9374999999999999,1]}}},
  {"p":4,"N":15,"methods":{"nsga3":{"x":[4.163336342344337e-17,0.21307177364706412,0.2844225213450512,0.33624413782387075,0.37919279631210284,0.4173804324337021,0.45283551557468565,0.48645546592693,0.5198957261997506,0.5538749560003372,0.5889028620614742,0.6268827060499872,0.6695667928084711,0.7208989599091065,0.7912047966466105,1]},"umod":{"x":[0.012725885288826372,0.2078674270727648,0.2961898830151705,0.36223939726816523,0.4163401551759704,0.47044560450710593,0.5151872798737207,0.553841365307731,0.5961726899787225,0.6403427599462277,0.6807945301963629,0.7241467713498833,0.7697041143484389,0.8213163121325003,0.8855286096315261,0.9931934353542473]},"ols":{"x":[0,0.125,0.1875,0.25,0.3125,0.375,0.43750000000000006,0.5,0.5625,0.625,0.6875000000000001,0.7499999999999999,0.8124999999999998,0.8749999999999999,0.9374999999999999,1]}}},
  {"p":4,"N":31,"methods":{"nsga3":{"x":[4.163336342344337e-17,0.15599720848521936,0.20998899334757692,0.24880168187844048,0.2803203817415948,0.3073587569455209,0.33141997605267537,0.35335978686404645,0.37386702222780843,0.3929050992242191,0.4111695506452566,0.4287273532168637,0.4457325094492813,0.4623301853766799,0.47869665799661676,0.49488015710327127,0.5110191969932676,0.5271950439083548,0.5435095492336959,0.5602830530449413,0.5770842187001489,0.5945827444288775,0.6127009866067706,0.6317781508031551,0.6521462638448751,0.6737831436462808,0.6976493214406964,0.7244167079197981,0.7556192996489813,0.793955708237763,0.847142257844963,1]},"umod":{"x":[0.01392659140845802,0.20503218522682548,0.2708208323618074,0.31026110451903904,0.33919873952240925,0.36393460018191126,0.38966386182708934,0.4127387041552105,0.43911242663154787,0.4621872215122778,0.4830721310141184,0.5015479363518325,0.5200394190852553,0.5362731823764819,0.5531375212248232,0.5712217721041666,0.5899924285325092,0.6086245723628502,0.6270858721161099,0.6479779012320279,0.6660763793777122,0.6847880056051591,0.703464393189603,0.7213239992270976,0.7405094244344957,0.7620069617422207,0.7816120691377595,0.7994062988696398,0.8223314295010313,0.8458425877168962,0.8856721430544657,0.9933155134087498]},"ols":{"x":[0,0.0625,0.09375,0.125,0.15625,0.1875,0.21875,0.25,0.28125,0.3125,0.34375000000000006,0.375,0.4062500000000003,0.43750000000000006,0.4687499999999998,0.5,0.53125,0.5625,0.59375,0.625,0.6562500000000001,0.6875000000000001,0.7187500000000002,0.7499999999999999,0.7812499999999998,0.8124999999999998,0.8437499999999998,0.8749999999999999,0.90625,0.9374999999999999,0.9687499999999999,1]}}},
  {"p":9,"N":9,"methods":{"nsga3":{"x":[0,0.2647972899074237,0.35272079508696597,0.41884693088773756,0.47689230101746743,0.5326700619875555,0.5903664726948502,0.6559616615711477,0.7425033559671648,1]},"umod":{"x":[0.016831521464772986,0.21581671715312756,0.3549798923581846,0.45485873293975465,0.5359813818167035,0.6043008949932633,0.6693874529028148,0.7383255814196469,0.8221764607031272,0.9942556489806575]},"ols":{"x":[0,0.12500000000000006,0.25000000000000006,0.37499999999999994,0.5,0.6249999999999999,0.75,0.8749999999999999,0.9375,1]}}},
  {"p":9,"N":15,"methods":{"nsga3":{"x":[5.551115123125783e-17,0.21410572143821396,0.28556227907170784,0.3375994687018052,0.38064731851920663,0.418856948382449,0.45424097979052597,0.48806502020610487,0.5214310246025105,0.5552374588233183,0.5903750412287938,0.6282653298113,0.6708540485396947,0.7221410714675375,0.7922471646995187,1]},"umod":{"x":[0.0165638093942794,0.25418541653397875,0.3409711188695965,0.4055767106366159,0.45694657434006036,0.508159847503026,0.548808721303517,0.5856761226951106,0.6277314180235976,0.66802052505635,0.7070158937310046,0.7466774200755757,0.7866271970895857,0.8358597079113738,0.8958041577787319,0.9943685684343609]},"ols":{"x":[0,0.12500000000000006,0.18750000000000008,0.25000000000000006,0.3124999999999998,0.37499999999999994,0.43750000000000006,0.5,0.5624999999999999,0.6249999999999999,0.6875,0.75,0.8125,0.8749999999999999,0.9375,1]}}},
  {"p":9,"N":31,"methods":{"nsga3":{"x":[0,0.1567776998276964,0.21106581339131725,0.250063179365396,0.2815937442157457,0.308748090723031,0.3327883215118459,0.3548157853746484,0.3752436188725861,0.3944500854104781,0.4126899932777973,0.43028660850390293,0.44734051242624895,0.4639097331055793,0.48033008359722035,0.49651250318943135,0.5126089578099194,0.5287900225851202,0.5451149849491013,0.5616973292350037,0.5786242465848292,0.5960862526502226,0.6142570412119291,0.6332863823961082,0.6534647961677453,0.6751975723304511,0.6989875679688722,0.7256887629848466,0.7567829025874941,0.7950086682198547,0.8479981341983693,1]},"umod":{"x":[0.01662490314143973,0.24025408604947035,0.3125776885335024,0.35836991025718856,0.3891387688098589,0.41685927162627595,0.44200099744443283,0.4656207296268678,0.4888938364754574,0.5113441447688315,0.5313721964232713,0.5486143417567403,0.5651973028227033,0.5823835769031722,0.5984790751145055,0.6143814129461227,0.6371051527440357,0.6517564092404023,0.670526287269611,0.6872656967662804,0.7049937356318251,0.7227670048258534,0.7402732673359547,0.7582256642121507,0.775342813247516,0.7940221752821169,0.8134751973517338,0.8327653573050099,0.8549898775129611,0.8817387889361954,0.9128969219342935,0.9943048111243177]},"ols":{"x":[0,0.06250000000000007,0.09375000000000025,0.12500000000000006,0.15624999999999986,0.18750000000000008,0.2187500000000003,0.25000000000000006,0.2812499999999997,0.3124999999999998,0.3437499999999998,0.37499999999999994,0.4062500000000004,0.43750000000000006,0.4687499999999998,0.5,0.5312500000000001,0.5624999999999999,0.5937499999999998,0.6249999999999999,0.6562499999999998,0.6875,0.7187500000000001,0.75,0.78125,0.8125,0.8437499999999998,0.8749999999999999,0.90625,0.9375,0.9687500000000001,1]}}}
];

// The scalar Appendix F.1 example and the symmetric vector example use separate models.
const SVG_NS='http://www.w3.org/2000/svg';
const blue='#2456b0',teal='#087e83',gold='#cf8524',purple='#8252aa',ink='#183451',grid='#e3eaf1',muted='#607186';
function el(tag,attrs={},label){const e=document.createElementNS(SVG_NS,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(attrs['font-size'])e.style.fontSize=attrs['font-size']+'px';if(label!==undefined)e.textContent=label;return e;}
function add(root,tag,attrs,label){const e=el(tag,attrs,label);root.append(e);return e;}
function line(root,x1,y1,x2,y2,color=grid,dash){return add(root,'line',{x1,y1,x2,y2,stroke:color,...(dash?{'stroke-dasharray':dash}:{})});}
function plot(root,{W=440,H=260,xmax=1,ymax=1,xlabel='w',ylabel='',xticks=[0,.5,1],yticks=[0,.5,1],square=false,compact=false}={}){
 const narrow=window.matchMedia('(max-width: 620px)').matches;
 const left=compact?50:narrow?64:55,right=22,top=30,bottom=compact?52:narrow?54:47,tickFont=compact?19:narrow?18:14,labelFont=compact?19:narrow?19:15;
 if(square){W=compact?320:narrow?360:W;H=top+(W-left-right)*ymax/xmax+bottom;}
 root.setAttribute('viewBox',`0 0 ${W} ${H}`);root.replaceChildren();
 const x=v=>left+(W-left-right)*v/xmax,y=v=>H-bottom-(H-bottom-top)*v/ymax;
 root.dataset.xUnitScale=(W-left-right)/xmax;root.dataset.yUnitScale=(H-bottom-top)/ymax;
 for(const tick of yticks){line(root,left,y(tick),W-right,y(tick));add(root,'text',{x:left-9,y:y(tick)+4,'text-anchor':'end',fill:muted,'font-size':tickFont},String(tick));}
 for(const tick of xticks){line(root,x(tick),H-bottom,x(tick),H-bottom+5,muted);add(root,'text',{x:x(tick),y:H-bottom+23,'text-anchor':'middle',fill:muted,'font-size':tickFont},String(tick));}
 line(root,left,top,left,H-bottom,ink);line(root,left,H-bottom,W-right,H-bottom,ink);
 add(root,'text',{x:W-right,y:H-7,'text-anchor':'end',fill:ink,'font-size':labelFont},xlabel);
 add(root,'text',{x:left,y:18,fill:ink,'font-size':labelFont},ylabel);return {x,y,left,right,top,bottom,W,H};
}
function path(root,pts,p,color=blue,width=3,dash){return add(root,'path',{d:pts.map((a,i)=>(i?'L':'M')+p.x(a[0]).toFixed(2)+','+p.y(a[1]).toFixed(2)).join(' '),fill:'none',stroke:color,'stroke-width':width,'stroke-linejoin':'round',...(dash?{'stroke-dasharray':dash}:{})});}
const curve=Array.from({length:241},(_,i)=>objectives(i/240));
const fmt=v=>v.toFixed(3),sci=v=>v<1e-12?'0':v.toExponential(2);
{
 const lab=document.querySelector('[data-surf-coverage]'),gear=lab.querySelector('[data-gear]'),segments=lab.querySelector('[data-segments]');
 const methods={uniform:{label:'Uniform Weight',color:blue,symbol:'●'},surf:{label:'SURF (ours)',color:teal,symbol:'○'},nsga3:{label:'NSGA-III',color:gold,symbol:'▲'},umod:{label:'UMOD',color:purple,symbol:'◆'},ols:{label:'OLS',color:'#be4f79',symbol:'+'}};
 const M=4000,xs=Array.from({length:M+1},(_,i)=>i/M),arc=[0],evaluation=x=>[(1-x)**2,x*x];
 for(let i=1;i<=M;i++){const a=evaluation(xs[i-1]),b=evaluation(xs[i]);arc.push(arc[i-1]+Math.hypot(b[0]-a[0],b[1]-a[1]));}
 const total=arc[M],at=x=>{const i=Math.min(M-1,Math.floor(x*M));return arc[i]+(x*M-i)*(arc[i+1]-arc[i]);};
 const inverse=q=>{let lo=0,hi=M;const target=q*total;while(hi-lo>1){const mid=(lo+hi)>>1;if(arc[mid]<target)lo=mid;else hi=mid;}return (lo+(target-arc[lo])/(arc[hi]-arc[lo]))/M;};
 const update=()=>{
   const p=+gear.value,N=+segments.value,r=Math.sqrt(p),record=baselines.find(c=>c.p===p&&c.N===N);
   const points={uniform:Array.from({length:N+1},(_,n)=>{const w=n/N;return r*w/(1+(r-1)*w);}),surf:Array.from({length:N+1},(_,n)=>inverse(n/N)),...Object.fromEntries(Object.entries(record.methods).map(([key,value])=>[key,value.x]))};
   const chosen=[...lab.querySelectorAll('.coverage-methods input:checked')].map(e=>e.value),root=lab.querySelector('[data-coverage-plot]'),axes=plot(root,{square:true,xticks:[0,.25,.5,.75,1],yticks:[0,.25,.5,.75,1],xlabel:'First evaluation objective',ylabel:'Second evaluation objective'});
   path(root,xs.filter((_,i)=>i%20===0).map(evaluation),axes,'#adb7ca',3);
   for(const key of ['surf',...chosen.filter(k=>k!=='surf')].filter(k=>chosen.includes(k))){
    const method=methods[key];for(const x of points[key]){
     const z=evaluation(x),cx=axes.x(z[0]),cy=axes.y(z[1]),attrs={'data-coverage-method':key,stroke:method.color,'stroke-width':1.8};let dot;
     if(key==='nsga3')dot=add(root,'path',{...attrs,d:`M${cx} ${cy-5}L${cx+5} ${cy+4}L${cx-5} ${cy+4}Z`,fill:method.color});
     else if(key==='umod')dot=add(root,'path',{...attrs,d:`M${cx} ${cy-5}L${cx+5} ${cy}L${cx} ${cy+5}L${cx-5} ${cy}Z`,fill:method.color});
     else if(key==='ols')dot=add(root,'path',{...attrs,d:`M${cx-5} ${cy}H${cx+5}M${cx} ${cy-5}V${cy+5}`,fill:'none'});
     else dot=add(root,'circle',{...attrs,cx,cy,r:key==='surf'?6.5:4,fill:key==='surf'?'white':method.color});
     add(dot,'title',{},`${method.label}: (${z[0].toFixed(3)}, ${z[1].toFixed(3)})`);
    }
   }
   const results=lab.querySelector('[data-coverage-results]');results.replaceChildren();
   if(chosen.length){const header=document.createElement('div');header.className='coverage-result-row coverage-result-head';for(const label of ['Method','Arc-gap CV','Front span']){const cell=document.createElement('span');cell.textContent=label;header.append(cell);}results.append(header);}
   for(const key of chosen){const positions=points[key],gaps=positions.slice(1).map((x,i)=>at(x)-at(positions[i])),mean=gaps.reduce((a,b)=>a+b,0)/N,cv=Math.sqrt(gaps.reduce((a,b)=>a+(b-mean)**2,0)/N)/mean,span=(at(positions.at(-1))-at(positions[0]))/total;
    const row=document.createElement('div');row.className='coverage-result-row';row.dataset.coverageResult=key;row.dataset.cv=cv;row.dataset.span=span;
    for(const [i,value]of [methods[key].label,cv.toFixed(3),(100*span).toFixed(1)+'%'].entries()){const cell=document.createElement(i?'strong':'span');cell.textContent=value;if(!i)cell.style.color=methods[key].color;row.append(cell);}results.append(row);
   }
   lab.querySelector('[data-metric]').textContent=chosen.length?`${N+1} solutions per method · p = ${p}`:'No methods selected.';
   lab.dataset.p=p;lab.dataset.segments=N;lab.setAttribute('aria-busy','false');
 };
 gear.addEventListener('change',update);
 segments.addEventListener('change',update);
 lab.querySelectorAll('.coverage-methods input').forEach(e=>e.addEventListener('change',update));
 window.addEventListener('resize',update);
 update();
}

{
 const lab=document.querySelector('.dial-lab'),slider=lab.querySelector('#dial-weight');
 const update=()=>{
  const w=+slider.value,xv=optimum(w),point=objectives(xv),fraction=phi(w),velocity=speed(w),length=fraction*totalLength;
  const put=(selector,value)=>lab.querySelector(selector).textContent=value;
  put('#dial-value',fmt(w));put('[data-dial-w]',fmt(w));put('[data-dial-x]',fmt(xv));put('[data-dial-point]',`(${fmt(point[0])}, ${fmt(point[1])})`);put('[data-dial-speed-value]',fmt(velocity));put('[data-dial-length]',fmt(length));put('[data-dial-fraction]',`${(100*fraction).toFixed(1)}%`);
  const theta=Math.PI*(1-w),nx=70+43*Math.cos(theta),ny=78-43*Math.sin(theta),ax=70+52*Math.cos(theta),ay=78-52*Math.sin(theta);
  lab.querySelector('[data-gauge-needle]').setAttribute('d',`M70 78 L${nx} ${ny}`);lab.querySelector('[data-gauge-arc]').setAttribute('d',w===0?'M18 78':`M18 78 A52 52 0 ${w>1?1:0} 1 ${ax} ${ay}`);
  const front=lab.querySelector('[data-dial-front]'),fp=plot(front,{W:700,square:true,xmax:1.5,ymax:.5,xticks:[0,.5,1,1.5],yticks:[0,.25,.5],xlabel:'h₁(u)',ylabel:'h₂(u)'});
  path(front,curve,fp,'#c7d4e0',4);path(front,Array.from({length:121},(_,i)=>objectives(xv*i/120)),fp,teal,5);
  add(front,'circle',{cx:fp.x(point[0]),cy:fp.y(point[1]),r:7,fill:gold,stroke:'white','stroke-width':2});
  const spRoot=lab.querySelector('[data-dial-speed]'),sp=plot(spRoot,{ymax:9.5,yticks:[0,3,6,9],ylabel:'v(w)'});
  path(spRoot,Array.from({length:241},(_,i)=>[i/240,speed(i/240)]),sp,blue);line(spRoot,sp.x(w),sp.y(0),sp.x(w),sp.y(velocity),gold,'4 4');add(spRoot,'circle',{cx:sp.x(w),cy:sp.y(velocity),r:6,fill:gold});
  const cdfRoot=lab.querySelector('[data-dial-cdf]'),cp=plot(cdfRoot,{ylabel:'Φ(w)'});
  path(cdfRoot,Array.from({length:241},(_,i)=>[i/240,phi(i/240)]),cp,teal);line(cdfRoot,cp.x(w),cp.y(0),cp.x(w),cp.y(fraction),gold,'4 4');line(cdfRoot,cp.x(0),cp.y(fraction),cp.x(w),cp.y(fraction),gold,'4 4');add(cdfRoot,'circle',{cx:cp.x(w),cy:cp.y(fraction),r:6,fill:gold});
  put('[data-dial-observation]',`At w = ${fmt(w)}, the solution has traversed ${(100*fraction).toFixed(1)}% of the front. Equal weight steps cover different distances along the curve.`);
  lab.dataset.currentWeight=w;lab.dataset.currentFraction=fraction;
 };
 window.addEventListener('resize',update); slider.addEventListener('input',update);lab.querySelector('[data-dial-step="weight"]').addEventListener('click',()=>{slider.value=+slider.value>=.999?0:Math.min(1,+slider.value+.1);update();});
 lab.querySelector('[data-dial-step="arc"]').addEventListener('click',()=>{const current=phi(+slider.value);slider.value=current>=.999?0:inversePhi(Math.min(1,current+.1));update();});
 lab.querySelector('[data-dial-reset]').addEventListener('click',()=>{slider.value=.25;update();});update();
}
{
 const lab=document.querySelector('.preference-lab'),slider=lab.querySelector('#preference-position'),segments=lab.querySelector('#preference-segments'),index=lab.querySelector('#preference-index');
 const update=()=>{
  const N=+segments.value,n=+slider.value,q=n/N,w=refineInversePhi(q),u=refineOptimum(w),point=refineObjectives(u),percent=(100*q).toFixed(1)+'%';
  index.value=n;const put=(selector,value)=>lab.querySelector(selector).textContent=value;
  put('[data-preference-value]',`${n}/${N} · ${percent}`);put('[data-preference-q]',`${n}/${N} · ${percent}`);put('[data-preference-w]',fmt(w));put('[data-preference-u]',`(${fmt(u[0])}, ${fmt(u[1])})`);
  const choose=i=>{slider.value=Math.max(0,Math.min(N,i));update();};
  const mark=(root,axes,i,xy)=>{
   const dot=add(root,'circle',{cx:axes.x(xy[0]),cy:axes.y(xy[1]),r:i===n?7:N>24?3:4,fill:i===n?gold:'#a7bdcb',stroke:'white','stroke-width':1.2,role:'button',tabindex:i===n?'0':'-1','aria-pressed':String(i===n),'aria-label':`Front position ${i} of ${N}, ${(100*i/N).toFixed(1)} percent`,'data-preference-grid-index':i});
   dot.style.cursor='pointer';dot.addEventListener('click',()=>choose(i));dot.addEventListener('keydown',e=>{const move={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[e.key];if(move!==undefined||e.key==='Home'||e.key==='End'){e.preventDefault();choose(e.key==='Home'?0:e.key==='End'?N:n+move);root.querySelector(`[data-preference-grid-index="${+slider.value}"]`).focus();}});
  };
  const root=lab.querySelector('[data-preference-cdf]'),axes=plot(root,{square:true,xlabel:'w',ylabel:'Φ(w)',xticks:[0,.25,.5,.75,1],yticks:[0,.25,.5,.75,1]});
  path(root,Array.from({length:301},(_,i)=>[i/300,refinePhi(i/300)]),axes,blue,3);
  line(root,axes.x(0),axes.y(q),axes.x(w),axes.y(q),gold,'5 4');line(root,axes.x(w),axes.y(q),axes.x(w),axes.y(0),gold,'5 4');
  if(w>.015)add(root,'path',{d:`M${axes.x(w)-9} ${axes.y(q)-4}L${axes.x(w)} ${axes.y(q)}L${axes.x(w)-9} ${axes.y(q)+4}`,fill:'none',stroke:gold,'stroke-width':2});
  if(q>.015)add(root,'path',{d:`M${axes.x(w)-4} ${axes.y(0)-9}L${axes.x(w)} ${axes.y(0)}L${axes.x(w)+4} ${axes.y(0)-9}`,fill:'none',stroke:gold,'stroke-width':2});
  for(let i=0;i<=N;i++)mark(root,axes,i,[refineInversePhi(i/N),i/N]);
  const front=lab.querySelector('[data-preference-front]'),fp=plot(front,{square:true,xlabel:'h₁(𝐮)',ylabel:'h₂(𝐮)',xticks:[0,.25,.5,.75,1],yticks:[0,.25,.5,.75,1]});
  path(front,Array.from({length:301},(_,i)=>refineObjectives(refineOptimum(i/300))),fp,'#bccad8',3);
  path(front,Array.from({length:201},(_,i)=>refineObjectives(refineOptimum(w*i/200))),fp,teal,4);
  for(let i=0;i<=N;i++)mark(front,fp,i,refineObjectives(refineOptimum(refineInversePhi(i/N))));
  put('[data-preference-observation]',`Position ${n}/${N} reaches ${percent} of the front using wₙ = ${fmt(w)}. The objective values are (${fmt(point[0])}, ${fmt(point[1])}).`);
  lab.dataset.preference=q;lab.dataset.weight=w;lab.dataset.frontFraction=refinePhi(w);lab.dataset.segments=N;lab.dataset.targetIndex=n;
 };
 slider.addEventListener('input',update);index.addEventListener('input',()=>{if(index.value==='')return;slider.value=Math.max(0,Math.min(+segments.value,Math.round(+index.value)));update();});
 segments.addEventListener('change',()=>{const fraction=+slider.value/+slider.max,N=Math.max(1,Math.min(100,Math.round(+segments.value)||12));segments.value=N;slider.max=N;index.max=N;slider.value=Math.round(fraction*N);update();});
 window.addEventListener('resize',update);update();
}
{
 const lab=document.querySelector('.refinement-lab'),segments=lab.querySelector('#refine-segments'),inner=lab.querySelector('#refine-inner'),round=lab.querySelector('#refine-round'),maxRound=+round.max;
 const cached=new Map();let history,timer;
 const getHistory=()=>{const N=+segments.value,K=inner.value==='exact'?Infinity:+inner.value,key=`${N}/${K}`;if(!cached.has(key))cached.set(key,runSURF(N,K,maxRound));history=cached.get(key);};
 const update=()=>{
  const t=+round.value,N=+segments.value,h=history[t],put=(selector,value)=>lab.querySelector(selector).textContent=value;
  const sum=h.cdfError+h.innerError;put('[data-refine-round]',t);put('[data-refine-cdf-value]',sci(h.cdfError));put('[data-refine-inner-value]',sci(h.innerError));put('[data-refine-sum-value]',sci(sum));
  const front=lab.querySelector('[data-refine-front]'),fp=plot(front,{compact:true,square:true,xticks:[0,.5,1],yticks:[0,.5,1],xlabel:'h₁(𝐮)',ylabel:'h₂(𝐮)'});
  path(front,Array.from({length:301},(_,i)=>refineObjectives(refineOptimum(i/300))),fp,'#b9c8d7',3);if(t>0)path(front,h.points,fp,'#9bb4da',1.5,'4 4');
  for(let n=0;n<=N;n++){
   const target=refineObjectives(refineOptimum(refineInversePhi(n/N))),current=h.points[n],r=N>24?3:4;
   add(front,'circle',{cx:fp.x(target[0]),cy:fp.y(target[1]),r:r+1.5,fill:'white',stroke:teal,'stroke-width':1.5,'data-reference-target':''});
   const dot=add(front,'circle',{cx:fp.x(current[0]),cy:fp.y(current[1]),r,fill:blue,stroke:'white','stroke-width':1,'data-current-solution':''});add(dot,'title',{},t===0?`All ${N+1} slots start at objective values (0.8, 0.8)`:`Slot ${n}: w = ${h.weights[n].toFixed(3)}, objective values (${current[0].toFixed(3)}, ${current[1].toFixed(3)})`);
  }
  const root=lab.querySelector('[data-refine-cdf]'),p=plot(root,{compact:true,square:true,xticks:[0,.5,1],yticks:[0,.5,1],ylabel:'Φₜ(w), Φ(w)'});
  path(root,Array.from({length:301},(_,i)=>[i/300,refinePhi(i/300)]),p,teal,3);path(root,Array.from({length:301},(_,i)=>[i/300,interpolateGrid(h.cdf,i/300)]),p,blue,2,'6 4');
  h.weights.forEach(w=>add(root,'circle',{cx:p.x(w),cy:p.y(interpolateGrid(h.cdf,w)),r:3,fill:blue,stroke:'white','stroke-width':1}));
  const errorRoot=lab.querySelector('[data-refine-errors]'),ep=plot(errorRoot,{W:320,H:330,compact:true,xmax:maxRound,ymax:1.5,xticks:[0,10,20],yticks:[0,.5,1,1.5],xlabel:'Round t',ylabel:'Error'});
  for(const [key,color]of [['cdf',blue],['inner',teal],['sum',purple]]){
   const value=z=>key==='cdf'?z.cdfError:key==='inner'?z.innerError:z.cdfError+z.innerError;
   path(errorRoot,history.slice(0,t+1).map(z=>[z.t,value(z)]),ep,color,key==='sum'?3.5:2.5).setAttribute('data-error-trace',key);
   add(errorRoot,'circle',{cx:ep.x(t),cy:ep.y(value(h)),r:4,fill:color,'data-error-current':key});
  }
  put('[data-refine-observation]',t===0?`Initialization: all ${N+1} slots share objective values (0.8, 0.8). No inner steps have been taken.`:`Round ${t}: ${N+1} slots use ${inner.value==='exact'?'exact scalarized solutions':inner.value+' gradient '+(+inner.value===1?'step':'steps')+' per round'}.`);
  lab.dataset.round=t;lab.dataset.cdfError=h.cdfError;lab.dataset.innerError=h.innerError;lab.dataset.sumError=sum;
 };
 const stop=()=>{if(timer)clearInterval(timer);timer=undefined;const b=lab.querySelector('[data-refine-play]');b.textContent='Play rounds';b.setAttribute('aria-pressed','false');};
 const next=()=>{if(+round.value>=maxRound){stop();return;}round.value=+round.value+1;update();if(+round.value>=maxRound)stop();};
 window.addEventListener('resize',update);round.addEventListener('input',()=>{stop();update();});
 for(const e of [segments,inner])e.addEventListener('change',()=>{stop();round.value=0;getHistory();update();});
 lab.querySelector('[data-refine-next]').addEventListener('click',()=>{stop();next();});lab.querySelector('[data-refine-reset]').addEventListener('click',()=>{stop();round.value=0;update();});
 lab.querySelector('[data-refine-play]').addEventListener('click',()=>{if(timer)stop();else{if(+round.value===maxRound)round.value=0;timer=setInterval(next,280);const b=lab.querySelector('[data-refine-play]');b.textContent='Pause';b.setAttribute('aria-pressed','true');}});
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});getHistory();update();
}

// Start the slide animation only while visible; keep playback under reader control.
for(const figure of document.querySelectorAll('[data-surf-animation]')){
 const image=figure.querySelector('[data-motion-image]'),button=figure.querySelector('[data-motion-toggle]');
 const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
 let wantsToPlay=!motion.matches,inView=false,playing=false;
 const sync=()=>{
  const next=wantsToPlay&&inView&&!document.hidden;
  if(next!==playing){image.src=next?image.dataset.motionSrc:image.dataset.stillSrc;playing=next;}
  button.textContent=playing?'Stop animation':'Play animation';button.setAttribute('aria-pressed',String(playing));figure.dataset.playing=String(playing);
 };
 button.hidden=false;button.addEventListener('click',()=>{wantsToPlay=!playing;sync();});
 new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;sync();},{threshold:0.05}).observe(figure);
 motion.addEventListener('change',event=>{wantsToPlay=!event.matches;sync();});
 document.addEventListener('visibilitychange',sync);sync();
}

// Keep full equations readable and keyboard-scrollable when a panel is narrow.
for (const equation of document.querySelectorAll('.math-block .katex-display')) {
 const block=equation.closest('.math-block'),hint=block.querySelector('.math-scroll-hint');
 const update=()=>{
  const scrolls=equation.clientWidth>0&&equation.scrollWidth>equation.clientWidth+1;
  hint.hidden=!scrolls;
  if(scrolls){equation.tabIndex=0;equation.setAttribute('role','region');equation.setAttribute('aria-label',block.dataset.equationLabel||'Equation');}
  else{equation.removeAttribute('tabindex');equation.removeAttribute('role');equation.removeAttribute('aria-label');}
 };
 if('ResizeObserver' in window)new ResizeObserver(update).observe(equation);
 window.addEventListener('resize',update);
 document.fonts?.ready.then(update);
 update();
}

for (const hint of document.querySelectorAll('.table-hint')) {
  const table = hint.previousElementSibling;
  const update = () => {
    hint.hidden = table.scrollWidth <= table.clientWidth + 1;
    table.tabIndex = hint.hidden ? -1 : 0;
  };
  new ResizeObserver(update).observe(table);
  document.fonts.ready.then(update);
}

document.querySelector('[data-copy]').addEventListener('click', async event => {
  const button = event.currentTarget;
  const citation = document.getElementById(button.dataset.copy);
  const status = button.nextElementSibling;
  try {
    await navigator.clipboard.writeText(citation.textContent);
    status.textContent = 'Citation copied.';
  } catch {
    window.getSelection().selectAllChildren(citation);
    status.textContent = 'Citation selected. Use your browser’s Copy command.';
  }
});
})();

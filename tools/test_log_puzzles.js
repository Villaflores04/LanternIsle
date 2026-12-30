// Run: node tools/test_log_puzzles.js
const fs=require('fs'),path=require('path'),assert=require('assert');
const html=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
const m=html.match(/\/\* LOG-PUZZLE-LOGIC:start[\s\S]*?LOG-PUZZLE-LOGIC:end \*\//);
assert(m,'logic block not found in index.html');
const L=new Function(m[0]+';return{LOG_LAYOUTS,logParse,logReach,logMoves,logRoll,logFloor}')();

const SOLUTIONS=['AE AW BN','CE BS CW BN','CN AE BW CS DN BE CN'],MIN=[3,4,7];
const DIR={N:[0,-1],S:[0,1],E:[1,0],W:[-1,0]};
const key=(s,reach)=>s.logs.map(l=>l.id+l.cells.join('.')).join('|')+'/'+[...s.filled].sort((a,b)=>a-b)+'/'+Math.min(...reach);

L.LOG_LAYOUTS.forEach((rows,i)=>{
  const p=L.logParse(rows),name='Puzzle '+(i+1);
  assert(rows.length===8&&rows.every(r=>r.length===7),name+' size');

  // replay: each swing must be open to Pip from where he can walk
  let s=p.state,pip=p.start;
  const sol=SOLUTIONS[i].split(' ');
  sol.forEach((step,k)=>{const[dx,dz]=DIR[step[1]];
    assert(!L.logReach(p,s,pip).has(p.exit),name+' exit open before swing '+(k+1));
    const mv=L.logMoves(p,s,pip).find(v=>v.id===step[0]&&v.dx===dx&&v.dz===dz);
    assert(mv,name+' swing '+(k+1)+' ('+step+') is not possible');
    s=mv.state;pip=mv.stand});
  assert(L.logReach(p,s,pip).has(p.exit),name+' solution does not open the exit');

  // breadth-first search over (logs, filled water, the area Pip can walk)
  const first={s:p.state,pip:p.start,d:0},nodes=new Map([[key(p.state,L.logReach(p,p.state,p.start)),first]]),q=[first];
  let best=null;
  for(const n of q){const reach=L.logReach(p,n.s,n.pip);n.next=[];
    n.done=reach.has(p.exit);
    if(n.done){if(best===null)best=n.d;continue}
    for(const mv of L.logMoves(p,n.s,n.pip)){const k=key(mv.state,L.logReach(p,mv.state,mv.stand));
      let c=nodes.get(k);if(!c){c={s:mv.state,pip:mv.stand,d:n.d+1};nodes.set(k,c);q.push(c)}n.next.push(c)}}
  assert.strictEqual(sol.length,MIN[i],name+' solution length');
  assert.strictEqual(best,MIN[i],name+' minimum swings');

  // no dead ends: from every state the exit can still be reached
  const good=q.filter(n=>n.done),from=new Map();for(const n of q)for(const c of n.next){if(!from.has(c))from.set(c,[]);from.get(c).push(n)}
  const ok=new Set(good);for(const n of good)for(const b of from.get(n)||[])if(!ok.has(b)){ok.add(b);good.push(b)}
  assert.strictEqual(q.length-ok.size,0,name+' has a dead end');
  console.log(name+': solution ok, minimum '+best+' swings, '+q.length+' states, no dead ends');
});

// rule checks
const p=L.logParse(['X......','.......','~~~~~~~','.......','.AA....','.......','.......','P......']);
assert.strictEqual(L.logRoll(p,p.state,0,1,0,-1),null,'end hit must not move');
const r=L.logRoll(p,p.state,0,0,-1,-1);
assert(r.sunk&&r.path.length===2&&r.state.filled.every(c=>L.logFloor(p,r.state,c)),'log sinks and fills');
assert.strictEqual(p.state.logs.length,1,'input state unchanged');
console.log('All log puzzle tests passed');

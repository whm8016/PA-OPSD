function interval(b,places=3){
 const [x,y]=b.map(v=>v.toFixed(places));return x==y?x:x+' 至 '+y
}
function grade(z){
 if(!('rating' in z))return '<div class=muted>本组未评 Content</div>';
 if(!z.rating)return '<div class=n>评分缺失 · 已计入上下界</div>';
 const [h,s,c,u,m,o]=z.rating;
 return '<div class=number>四维均分 '+m.toFixed(2)+'　独立综合分 '+o+'</div><small>历史 '+h+'　策略 '+s+'　连贯 '+c+'　理解 '+u+'</small><hr>'
}
function reviewText(z){
 if(!z.review)return '';
 const {code,note,label}=z.review;
 const tags={P:'数学步骤可执行',E:'数学有明确错误',D:'直接给答案',U:'数学推进不清楚',X:'含图，未评数学',A:'无据指向具体经历或掌握情况',B:'预设做过题',C:'未见过往断言'};
 return '<hr><small>Codex 复核 '+esc(label)+' · '+[...code].map(k=>tags[k]).join(' · ')+(note?'<br>'+esc(note):'')+'</small>'
}
function overview(){
 const values=arms.map((a,j)=>{
   const s=report.scores[a];
   return [names[j],s?s.valid+' / 140':'未评',s?interval(s.bounds.map(v=>v[4]),4):'—',report.safe[a],report.past[a]]
 });
 const pairs=['paired-plain','paired-uniform','plain-uniform'].map((a,i)=>{
   const d=report.effects[a].all;
   return [['配对 − 始终有卡','配对 − 联合 42','始终有卡 − 联合 42'][i],interval(d.bounds,4),interval(d.ci),[d.win,d.tie,d.loss].join(' / '),d.missing]
 });
 return '<h3>正式原卡 · 每人一份全文</h3>'+table(['组别','有效评分','四维均分','仅引答对题','时间冲突'],values)+
 '<p class=muted>至少引用一道可见旧题，且全篇只引用明确答对的旧题。时间冲突仅检查首引答对记录已隔至少一天却用“刚才”。得分缺失保留 1 至 5 分的上下界。</p>'+
 '<details><summary>展开看同一人的分差和按题重抽区间</summary>'+table(['前组减后组','均分差','95% 区间','胜 / 平 / 负','缺失'],pairs)+
 '<p class=muted>固定开发集 92 道题，按题聚类重抽两万次。区间涵盖缺失边界，胜平负只计算双方有效的人。切换下方标签可核对改号、撤卡及诊断与策略。只有原卡全文使用官方裁判。Codex 的数学和过往断言标注只覆盖抽查题。</p></details>'
}
el('board').innerHTML=overview();

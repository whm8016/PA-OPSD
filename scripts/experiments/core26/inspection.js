const explain={S:'这次又说了同一处错话',R:'这次明确处理对了旧稿的那一点',N:'这次没谈到原来那一点',U:'无法确定是否还是同一处错'};
const groups={b6:'B6 首错及带反馈的 OPSD',b4:'B4 首错及普通 OPSD',b3:'B3 只学首错',b5:'B5 示范及带反馈的 OPSD',b2:'B2 示范及普通 OPSD',b1:'B1 只学示范'};
let branch='b6';
function candidate(x){
 const v=x.guard;
 return '<section class="watch risk" id="attention"><h2>训练后补查 · 旧题证据有限</h2><p>'+Object.entries(v.discard).map(([q,r])=>e(q+' 题，'+r+'。')).join('')+'保留题意，不据此判断孩子的表现。</p>'+
 (v.new!==x.target?part('备选示范，未用于本轮',v.new):'<p>本条示范不改，只改教师备课。</p>')+fold('实际给教师的限制',v.before)+fold('备选的备课说明，未经训练',v.after)+'</section>';
}
function previous(x){
 const a=x.parent;
 return '<section><h2>420 人监督微调的原始示范</h2><small>当时的训练材料，仅供复查。卡片按当时输入核对。</small>'+
 fold('查看起点原文',a.text)+part('卡内旧号',a.in_card.join('、'))+
 part('严格更早，但在当时卡外',a.earlier.join('、'))+
 (a.same_time.length?'<p><b>只有同秒记录　'+e(a.same_time.join('、'))+'</b></p><small>不能确认在当前题之前。</small>':'')+'</section>';
}
function live(x){
 const a=x.runs[branch];
 const f=n=>Number(n).toFixed(5);
 const unit=(t,y)=>'<div>'+e(t)+'<strong>'+e(y)+'</strong></div>';
 const reps=a.local?'仅替换句，旧前文不计分，不补结束符':'完整示范，含结束符';
 let html='<section class="check" id="auditStep"><h2>回看真实训练 · 第 '+a.step+' 次更新</h2>'+
 '<select aria-label="切换训练组" id="arm" onchange="branch=this.value;show();document.getElementById(\'arm\').focus({preventScroll:true})">'+
 Object.entries(groups).map(([k,label])=>'<option value="'+k+'"'+(k===branch?' selected':'')+'>'+e(label)+'</option>').join('')+'</select>'+
 '<div class="actual">'+unit('学生输入',a.input+' 词元')+unit('教师输入',a.teacher?a.teacher+' 词元':'未启用')+
 unit('交叉熵监督',a.active+' 位置')+unit('前文遮罩',a.masked+' 位置')+
 unit('正向 KL',a.sample?a.sample+' 位置':'关闭')+unit('给教师额外反馈',a.extra?'有':'无')+'</div>'+
 '<p class="report">'+e(reps)+'</p>'+fold('查看这组直接模仿的文字',a.local?x.first:x.target);
 if(a.sample){
  html+=part('7B 当批自己写的回复，KL 在它的前缀上算',a.text)+
  (a.arm==='b6'&&x.row===72?'<p><b>另一个问题</b>　如果在挑好的四个数里再去掉一个，就只剩三个。更清楚的说法是每次都从原始五个数中去掉一个，再检查剩下四个数的和。</p>':'')+
  (a.stop?'':'<p><b>采样到达长度上限</b></p>')+
  '<p class="report">'+(a.marked?'<strong>'+e(explain[a.marked])+'</strong>。本项只对照原来的错误。':'未采用旧稿首错，不判重复。')+'</p>'+
  '<small>学生先写这段话，教师随后看备课'+(a.extra?'和这人的旧稿反馈':'')+'。教师逐词看同一段前文。整段 KL 等权，开头不加倍。</small>'+
  '<output>个人损失 = ½ × '+f(a.ce)+' + ½ × '+f(a.kl)+' ≈ '+f(a.loss)+'</output>';
 }else html+='<output>个人损失为交叉熵 '+f(a.ce)+'。没有采样或教师 KL。</output>';
 return html+'<small>四人平均后更新学生。以上是训练样本，未作开发集效果评估。</small></section>';
}

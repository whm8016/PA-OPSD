import fs from 'node:fs/promises'
import {Workbook,SpreadsheetFile,FileBlob} from '@oai/artifact-tool'
import assert from 'node:assert/strict'
const folder=process.argv[2], tmp=process.argv[3]
const read=async name=>(await fs.readFile(folder+'/'+name+'.jsonl','utf8')).trim().split('\n').map(JSON.parse)
const items=await read('items'),edges=await read('edges'),audit=await read('samples')
const sheetFile=folder+'/LongTutor题库与知识路径.xlsx'
const wb=Workbook.create({defaultFont:'Helvetica Neue'})
const yn=b=>b?'是':'否'
const tables=[]
function add(name,id,header,widths,data,height,preview) {
 const s=wb.worksheets.add(name), rows=[header,...data]
 const col=header.length
 const r=s.getRangeByIndexes(0,0,rows.length,col)
 r.values=rows.map(a=>a.map(v=>typeof v==='string'&&v.startsWith('=')?"'"+v:v))
 const table=s.tables.add(r,true,id)
 table.style='TableStyleLight9'
 table.showFilterButton=true
 r.format.font={name:'Helvetica Neue',size:10,color:'#193047'}
 r.format.verticalAlignment='center'
 r.format.wrapText=true
 r.format.rowHeight=height
 widths.forEach((w,k)=>{s.getCell(0,k).format.columnWidthPx=w})
 const head=s.getRangeByIndexes(0,0,1,col)
 head.format.fill='#D5E9EB'
 head.format.font={name:'Helvetica Neue',size:10,bold:true,color:'#123951'}
 head.format.rowHeight=30
 head.format.horizontalAlignment='center'
 for(let i=1;i<rows.length;i++){
   let n=1
   rows[i].forEach((v,j)=>{
    let chars=Array.from(String(v??'')).reduce((a,c)=>a+(c.charCodeAt(0)>127?14:8),0)
    n=Math.max(n,Math.ceil(chars/(widths[j]-20)))
   })
   if(n*16+6>height) s.getCell(i,0).format.rowHeight=Math.min(405,n*16+6)
 }
 s.freezePanes.freezeRows(1)
 tables.push({name,rows,preview})
}
const clean=s=>s.replaceAll('$$','').replace(/\s+/gu,' ').trim()
const names={D:'差量',S:'总和',V:'逆推一量',F:'正向代入',allocation:'等量分配',comparison:'等量比较',place:'数位关系'}
add('题库','Bank',['题号','可见范围','题型','题干','各路径叶节点名称','含图引用','原路径数（去重）','旧末标签','末标签为叶','数学结构','选项','公开题簇'],
 [80,142,78,465,254,110,140,195,131,125,307,216],
 items.map(a=>[a.q,a.scope,a.kind,clean(a.stem),a.leaves.join('、'),yn(a.image),a.paths.length,a.last,yn(a.is_leaf),names[a.math?.operation]??'未编码',Object.entries(a.options).map(([k,v])=>k+' '+clean(String(v))).join('   ')||null,a.cluster]),48,'A1:F5')
add('知识路径','Routes',['题号','可见范围','来源体系','叶节点','完整知识路径（首尾去空格）'],[82,142,124,292,655],
 edges.map(a=>[a.q,a.scope,a.root,a.leaf,a.path]),34,'A1:E7')
add('已有数学结构','MathSkills',['题号','主关系','条件编码','所求编码','已有操作标签','题干'],[80,122,155,120,346,445],
 items.filter(a=>a.math).map(a=>[a.q,names[a.math.operation],a.math.condition,a.math.goal,a.math.kc.join('、'),clean(a.stem)]),53,'A1:F5')
add('旧配对核查','AuditPairs',['起点事件','题号','后续事件','后续题号','旧末标签','两题均为叶','有同名叶节点','有同一路径','共有完整路径'],[110,86,110,108,224,125,150,123,550],
 audit.map(a=>[String(a.i),a.q,String(a.next_i),a.next_q,a.tag,yn(a.is_leaf_both),yn(a.shared_leaf),yn(a.shared_path),a.common.join('。')||null]),36,'A1:I5')
add('口径','Guide',['项目','来源与解释'],[175,795],[
 ['题库范围','LongTutor 的 XES3G5M 题库。仅静态题库表示未在本次公开学习者样本中见到。工作簿不含学生身份、答案或解析。'],
 ['知识路径','逐题核对 LongTutor questions.jsonl 和 XES3G5M questions.json。每层去首尾空格，同题相同路径去重，保留不同体系。题干去除公式定界符并合并空白。'],
 ['叶节点','每条路径的最后一个节点。同名叶节点可能位于不同路径。旧末标签是公开提示中扁平列表的最后一项，静态题库部分按同规则重建。'],
 ['含图引用','题干或选项含 image_ 引用。表内保留引用，未对图像内容做推断。'],
 ['已有数学结构','来自项目中人工编码并代数核对的子集。未编码表示未知。plain 表示直接关系，outside 表示外部变化，base 求基准量，derived 求派生量，many 求多项。'],
 ['旧配对核查','固定训练池试验中已配出的错题与后续新题。以事件编号定位。路径重合只用于核对标签，不能保证两题解法相同。'],
 ['使用限制','目录元数据用于核查。训练中只从当折允许的记录学习词表和统计量。严格复现导师时须区分额外题库信息与公开提示。']
 ],40,'A1:B8')
wb.recalculate()
for (const {name,preview} of tables) {
 const blob=await wb.render({sheetName:name,range:preview,scale:0.82,format:'png'})
 await fs.writeFile(tmp+'/'+name+'.png',new Uint8Array(await blob.arrayBuffer()))
}
await (await SpreadsheetFile.exportXlsx(wb)).save(sheetFile)
const check=await SpreadsheetFile.importXlsx(await FileBlob.load(sheetFile))
for(const [i,{name,rows}] of tables.entries()){
 const s=check.worksheets.getItemAt(i)
 assert.equal(s.name,name)
 const vals=s.getRangeByIndexes(0,0,rows.length,rows[0].length).values
 assert.equal(vals.length,rows.length)
 for(let k=0;k<rows.length;k++){
   assert.equal(String(vals[k][0]),rows[k][0])
   if(k===0||k===Math.floor(rows.length/2)||k===rows.length-1)assert.deepEqual(vals[k],rows[k])
 }
 console.log(name,rows.length-1)
}
console.log((await check.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:5},maxChars:450})).ndjson)

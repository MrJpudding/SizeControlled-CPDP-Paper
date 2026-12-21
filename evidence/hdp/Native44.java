import java.util.*;
import java.io.*;
import java.nio.file.*;
import weka.core.Instance;
import weka.core.Instances;
import weka.classifiers.functions.Logistic;
import net.lifove.hdp.*;
import net.lifove.hdp.util.Utils;
import net.lifove.hdp.util.Utils.FeatureSelectors;
public class Native44 {
 public static class Capture extends Logistic {
  static ArrayList<Double> values=new ArrayList<>();
  static boolean recording;
  public void buildClassifier(Instances train)throws Exception{
   recording=false;super.buildClassifier(train);recording=true;
  }
  public double[] distributionForInstance(Instance x)throws Exception{
   if(!x.classIsMissing() && recording)throw new IllegalStateException("target class exposed");
   double[] p=super.distributionForInstance(x);
   if(recording)values.add(p[x.classAttribute().indexOfValue("buggy")]);
   return p;
  }
 }
 static Map<String,Instances> sources=new HashMap<>(),targets=new HashMap<>();
 static Instances load(String path)throws Exception{
  Instances d=new Instances(new BufferedReader(new FileReader(path)));
  d.setClassIndex(d.numAttributes()-1);return d;
 }
 static void run(String s,String t,boolean demo,int id,File dir,PrintWriter log)throws Exception{
  if(!sources.containsKey(s))sources.put(s,new MetricSelector(load(s),FeatureSelectors.GainRatio).getNewInstances());
  Instances a=sources.get(s);
  if(!targets.containsKey(t)){
   Instances b=load(t);
   for(int i=0;i<b.numInstances();i++)b.instance(i).setClassValue((i+(Boolean.getBoolean("flip")?1:0))%2);
   targets.put(t,b);
  }
  Instances b=targets.get(t);
  ArrayList<String> matches=new MetricMatcher(a,b,0.05,2).match();
  if(!matches.isEmpty()){
   Capture.values.clear();
   String result=new Runner().doHDP(false,a,b,"class","buggy","class","buggy",matches,0.05,true,FeatureSelectors.None,s,t,Capture.class.getName());
   if(result.isEmpty()||Capture.values.size()!=b.numInstances())throw new Exception("Runner failed "+id+" "+Capture.values.size());
   if(demo){
    String original=new Runner().doHDP(false,a,b,"class","buggy","class","buggy",matches,0.05,true,FeatureSelectors.None,s,t,Logistic.class.getName());
    if(!original.equals(result))throw new Exception("mismatch");
   }
   try(DataOutputStream f=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(new File(dir,id+".bin"))))){
    for(double v:Capture.values){if(!Double.isFinite(v)||v<0||v>1)throw new Exception("range");f.writeDouble(v);}
   }
  }
  log.println(id+","+s+","+t+","+(a.numAttributes()-1)+","+matches.size()+","+String.join("|",matches));
 }
 public static void main(String[] args)throws Exception{
  Locale.setDefault(Locale.US);
  File dir=new File(args[0]);dir.mkdirs();
  Thread.setDefaultUncaughtExceptionHandler((thread,error)->{error.printStackTrace();System.exit(2);});
  try(PrintWriter log=new PrintWriter(new FileWriter(new File(dir,"index.csv")),true)){
   log.println("id,source,target,selected,nmatch,matches");
   if(args.length==1){run("../hdp_original/data/sample.arff","../hdp_original/data/sample2.arff",true,0,dir,log);return;}
   int i=0;
   for(String edge:Files.readAllLines(Paths.get("data/edges.csv"))){
    String[] st=edge.replace("/","__").split(",");
    if(i%Integer.parseInt(args[2])==Integer.parseInt(args[1]))run("data/"+st[0]+".arff","data/"+st[1]+".arff",i<12,i,dir,log);
    i++;
   }
  }
 }
}


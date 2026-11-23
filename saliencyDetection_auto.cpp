#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

struct QueueNode {
    int node;
    float distance;
    bool operator>(const QueueNode& other) const { return distance > other.distance; }
};
struct Candidate { Point point; float score; };
static int pixelToNode(int x, int y, int width) { return y * width + x; }
static double colorDistance(const Vec3f& a, const Vec3f& b);

static Mat calculateSaliency(const Mat& image) {
    Mat f, blur, diff, result;
    image.convertTo(f, CV_32FC3, 1.0 / 255.0);
    GaussianBlur(f, blur, Size(0, 0), 7.0);
    absdiff(f, blur, diff);
    vector<Mat> c; split(diff, c);
    Mat sq = c[0].mul(c[0]) + c[1].mul(c[1]) + c[2].mul(c[2]);
    sqrt(sq, result);
    normalize(result, result, 0.0, 1.0, NORM_MINMAX);
    return result;
}

static Mat calculateEdges(const Mat& lab) {
    Mat l, gx, gy, mag, edges;
    vector<Mat> c; split(lab, c); l = c[0] / 255.0f;
    Sobel(l, gx, CV_32F, 1, 0, 3);
    Sobel(l, gy, CV_32F, 0, 1, 3);
    magnitude(gx, gy, mag);
    GaussianBlur(mag, mag, Size(3, 3), 0.7);
    normalize(mag, edges, 0.0, 1.0, NORM_MINMAX);
    return edges;
}

static Mat seedColorAffinity(const Mat& lab, const vector<Point>& seeds) {
    vector<Vec3f> samples;
    for (Point p : seeds) {
        // A small local patch makes the appearance model less sensitive to a single edge pixel.
        for (int dy=-2; dy<=2; dy+=2) for (int dx=-2; dx<=2; dx+=2) {
            int x=clamp(p.x+dx,0,lab.cols-1), y=clamp(p.y+dy,0,lab.rows-1);
            samples.push_back(lab.at<Vec3f>(y,x));
        }
    }
    const int k=min(6,static_cast<int>(samples.size()));
    Mat rows(static_cast<int>(samples.size()),3,CV_32F);
    for(int i=0;i<rows.rows;++i)for(int c=0;c<3;++c)rows.at<float>(i,c)=samples[i][c];
    Mat labels,centers;
    theRNG().state=0x5EED1234;
    kmeans(rows,k,labels,TermCriteria(TermCriteria::COUNT|TermCriteria::EPS,30,0.1),3,KMEANS_PP_CENTERS,centers);
    Mat affinity(lab.size(),CV_32F);
    const double colorScale=0.34;
    for(int y=0;y<lab.rows;++y)for(int x=0;x<lab.cols;++x){
        Vec3f p=lab.at<Vec3f>(y,x);double best=1e9;
        for(int i=0;i<centers.rows;++i){Vec3f c(centers.at<float>(i,0),centers.at<float>(i,1),centers.at<float>(i,2));best=min(best,colorDistance(p,c));}
        affinity.at<float>(y,x)=static_cast<float>(exp(-0.5*best*best/(colorScale*colorScale)));
    }
    return affinity;
}

// Estimate the typical background appearance from a narrow border band using robust medians/MADs.
static Mat borderForegroundEvidence(const Mat& lab, int bandWidth) {
    vector<float> samples[3];
    for (int y=0; y<lab.rows; ++y) for (int x=0; x<lab.cols; ++x) {
        if (x<bandWidth || y<bandWidth || x>=lab.cols-bandWidth || y>=lab.rows-bandWidth) {
            Vec3f p=lab.at<Vec3f>(y,x);
            for(int k=0;k<3;++k) samples[k].push_back(p[k]);
        }
    }
    Vec3f med, sigma;
    for(int k=0;k<3;++k) {
        auto m=samples[k].begin()+samples[k].size()/2;
        nth_element(samples[k].begin(),m,samples[k].end()); med[k]=*m;
        vector<float> dev; dev.reserve(samples[k].size());
        for(float v:samples[k]) dev.push_back(abs(v-med[k]));
        auto d=dev.begin()+dev.size()/2; nth_element(dev.begin(),d,dev.end());
        // Floors make clean white/black backgrounds useful while tolerating mild illumination variation.
        sigma[k]=max(k==0?12.0f:10.0f,1.4826f*(*d)*2.0f);
    }
    Mat evidence(lab.size(),CV_32F);
    for(int y=0;y<lab.rows;++y)for(int x=0;x<lab.cols;++x){
        Vec3f p=lab.at<Vec3f>(y,x); double d2=0;
        for(int k=0;k<3;++k){double z=(p[k]-med[k])/sigma[k];d2+=z*z;}
        evidence.at<float>(y,x)=static_cast<float>(1.0-exp(-0.5*d2));
    }
    return evidence;
}

static vector<Point> selectSeeds(const Mat& score, float cutoff, int maxSeeds, int spacing) {
    Mat localMax;
    dilate(score,localMax,getStructuringElement(MORPH_ELLIPSE,Size(9, 9)));
    vector<Candidate> c;
    for(int y=0;y<score.rows;++y)for(int x=0;x<score.cols;++x){
        float v=score.at<float>(y,x);
        if(v>=cutoff && v>=localMax.at<float>(y,x)-1e-6f)c.push_back({Point(x,y),v});
    }
    sort(c.begin(),c.end(),[](const Candidate&a,const Candidate&b){return a.score>b.score;});
    vector<Point> seeds;
    for(const auto& q:c){
        bool far=true;for(Point p:seeds)if((p-q.point).dot(p-q.point)<spacing*spacing){far=false;break;}
        if(far)seeds.push_back(q.point);
        if((int)seeds.size()>=maxSeeds)break;
    }
    if(seeds.empty()){Point p;minMaxLoc(score,nullptr,nullptr,nullptr,&p);seeds.push_back(p);}
    return seeds;
}

static double colorDistance(const Vec3f& a,const Vec3f& b) {
    double l=(a[0]-b[0])/100.0, aa=(a[1]-b[1])/128.0, bb=(a[2]-b[2])/128.0;
    return min(1.0,sqrt(l*l+aa*aa+bb*bb));
}

// Eight-way geodesic distance. Strong color changes and edges make crossing boundaries expensive;
// pixels unlike the automatically estimated background are cheaper to traverse.
static vector<float> dijkstra(const Mat& lab,const Mat& evidence,const Mat& edges,const vector<Point>& seeds) {
    const int w=lab.cols,h=lab.rows,n=w*h;
    vector<float> dist(n,numeric_limits<float>::infinity());
    priority_queue<QueueNode,vector<QueueNode>,greater<QueueNode>> pq;
    for(Point p:seeds){int id=pixelToNode(p.x,p.y,w);dist[id]=0;pq.push({id,0});}
    const int dx[8]={1,-1,0,0,1,1,-1,-1},dy[8]={0,0,1,-1,1,-1,1,-1};
    for(;!pq.empty();){
        QueueNode cur=pq.top();pq.pop();if(cur.distance>dist[cur.node]+1e-5f)continue;
        int x=cur.node%w,y=cur.node/w;
        for(int k=0;k<8;++k){
            int nx=x+dx[k],ny=y+dy[k];if(nx<0||nx>=w||ny<0||ny>=h)continue;
            double step=(dx[k]&&dy[k])?sqrt(2.0):1.0;
            double cd=colorDistance(lab.at<Vec3f>(y,x),lab.at<Vec3f>(ny,nx));
            double edge=0.5*(edges.at<float>(y,x)+edges.at<float>(ny,nx));
            double fg=0.5*(evidence.at<float>(y,x)+evidence.at<float>(ny,nx));
            double cost=0.025+0.55*cd+0.30*edge+0.65*(1.0-fg);
            int next=pixelToNode(nx,ny,w);float nd=static_cast<float>(cur.distance+step*cost);
            if(nd<dist[next]){dist[next]=nd;pq.push({next,nd});}
        }
    }
    return dist;
}

static Mat makeGrabCutMask(const Mat& evidence,const vector<float>& distances,const vector<Point>& seeds,
                           float foregroundCut,float pathTau) {
    Mat labels(evidence.size(),CV_8U,Scalar(GC_PR_BGD));
    // Otsu-derived evidence threshold defines probable object pixels; high confidence pixels seed GrabCut.
    for(int y=0;y<evidence.rows;++y)for(int x=0;x<evidence.cols;++x){
        float e=evidence.at<float>(y,x);
        float path=exp(-distances[pixelToNode(x,y,evidence.cols)]/pathTau);
        if(e>=foregroundCut && path>0.035f) labels.at<uchar>(y,x)=GC_PR_FGD;
        if(e>=min(0.92f,foregroundCut+0.28f)) labels.at<uchar>(y,x)=GC_FGD;
        if(e<foregroundCut*0.42f) labels.at<uchar>(y,x)=GC_BGD;
    }
    int band=max(2,min(evidence.cols,evidence.rows)/50);
    rectangle(labels,Rect(0,0,evidence.cols,band),Scalar(GC_BGD),FILLED);
    rectangle(labels,Rect(0,evidence.rows-band,evidence.cols,band),Scalar(GC_BGD),FILLED);
    rectangle(labels,Rect(0,0,band,evidence.rows),Scalar(GC_BGD),FILLED);
    rectangle(labels,Rect(evidence.cols-band,0,band,evidence.rows),Scalar(GC_BGD),FILLED);
    for(Point p:seeds)labels.at<uchar>(p.y,p.x)=GC_FGD;
    return labels;
}

static int retainSeedSupportedComponents(Mat& mask,const vector<Point>& seeds) {
    Mat labels,stats,centroids;int n=connectedComponentsWithStats(mask,labels,stats,centroids,8,CV_32S);
    if(n<=1)return 0;
    vector<int> hits(n,0);for(Point p:seeds)hits[labels.at<int>(p.y,p.x)]++;
    int chosen=0;double best=-1;
    for(int i=1;i<n;++i){double score=hits[i]*static_cast<double>(mask.total())+stats.at<int>(i,CC_STAT_AREA);if(score>best){best=score;chosen=i;}}
    Mat keep=Mat::zeros(mask.size(),CV_8U);if(chosen>0)keep.setTo(255,labels==chosen);mask=keep;
    return chosen>0?stats.at<int>(chosen,CC_STAT_AREA):0;
}

static Mat colorize(const Mat& f){Mat u8,out;f.convertTo(u8,CV_8U,255.0);applyColorMap(u8,out,COLORMAP_JET);return out;}
static Mat makeOverlay(const Mat& image,const Mat& mask){
    Mat out=image.clone();
    vector<vector<Point>> contours;
    findContours(mask.clone(),contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    // Use an outline instead of tinting every foreground pixel orange. This keeps real
    // color variation on the subject (such as the fish's gold gill plate) from looking
    // like a separate false-positive blob in the diagnostic overlay.
    drawContours(out,contours,-1,Scalar(0,255,0),2,LINE_AA);
    return out;
}

int main(int argc,char** argv){
    try{
        if(argc<2){cerr<<"Usage: "<<argv[0]<<" <image_path> [output_directory]\n";return 1;}
        Mat original=imread(argv[1],IMREAD_COLOR);if(original.empty())throw runtime_error(string("Cannot load image: ")+argv[1]);
        string outDir=argc>2?argv[2]:".";fs::create_directories(outDir);
        const int maxDimension=1600;double scale=min(1.0,double(maxDimension)/max(original.cols,original.rows));
        Mat image;resize(original,image,Size(),scale,scale,INTER_AREA);cout<<"Processing "<<image.cols<<" x "<<image.rows<<"\n";

        Mat lab8,lab;cvtColor(image,lab8,COLOR_BGR2Lab);lab8.convertTo(lab,CV_32FC3);
        Mat saliency=calculateSaliency(image),edges=calculateEdges(lab);
        int band=max(2,min(image.cols,image.rows)/35);
        Mat backgroundEvidence=borderForegroundEvidence(lab,band);
        // Blend broad foreground/background contrast with local contrast; neither cue dominates alone.
        Mat seedScore=0.75f*backgroundEvidence+0.25f*saliency;
        Mat seedScore8;seedScore.convertTo(seedScore8,CV_8U,255.0);
        Mat tmp;double seedOtsu=cv::threshold(seedScore8,tmp,0,255,THRESH_BINARY|THRESH_OTSU)/255.0;
        float seedCut=static_cast<float>(max(0.20,min(0.68,seedOtsu*0.85)));
        const int maxSeeds=80,seedSpacing=max(8,min(image.cols,image.rows)/90);
        vector<Point> seeds=selectSeeds(seedScore,seedCut,maxSeeds,seedSpacing);
        Mat colorAffinity=seedColorAffinity(lab,seeds);
        Mat broadSaliency;
        GaussianBlur(saliency,broadSaliency,Size(0,0),max(10.0,min(image.cols,image.rows)*0.04));
        normalize(broadSaliency,broadSaliency,0.0,1.0,NORM_MINMAX);
        // Require both contrast from the border background and appearance/contrast support over
        // a broad neighborhood. This prevents a smooth foreground blur from dominating the mask.
        Mat evidence; multiply(backgroundEvidence,colorAffinity,evidence); sqrt(evidence,evidence);
        evidence=evidence.mul(0.38f+0.62f*broadSaliency);
        Mat evidence8;evidence.convertTo(evidence8,CV_8U,255.0);
        double otsu=cv::threshold(evidence8,tmp,0,255,THRESH_BINARY|THRESH_OTSU)/255.0;
        float foregroundCut=static_cast<float>(max(0.20,min(0.58,otsu*1.08)));
        cout<<"Automatic foreground seeds: "<<seeds.size()<<" | evidence threshold: "<<foregroundCut<<"\n";

        vector<float> distances=dijkstra(lab,evidence,edges,seeds);
        const float pathTau=max(10.0f,min(35.0f,0.018f*max(image.cols,image.rows)));
        Mat labels=makeGrabCutMask(evidence,distances,seeds,foregroundCut,pathTau);
        Mat bgModel,fgModel;
        try{grabCut(image,labels,Rect(),bgModel,fgModel,5,GC_INIT_WITH_MASK);}
        catch(const cv::Exception&){cerr<<"GrabCut refinement failed; using automatic evidence/path mask.\n";}
        Mat mask=(labels==GC_FGD)|(labels==GC_PR_FGD);mask.convertTo(mask,CV_8U,255.0);
        morphologyEx(mask,mask,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(7,7)));
        int area=retainSeedSupportedComponents(mask,seeds);
        if(area==0){
            // Conservative fallback keeps only high-evidence pixels reached by a low-cost path.
            mask=Mat::zeros(image.size(),CV_8U);
            for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x)
                if(evidence.at<float>(y,x)>=foregroundCut&&distances[pixelToNode(x,y,image.cols)]<pathTau*2.0f)mask.at<uchar>(y,x)=255;
            morphologyEx(mask,mask,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(7,7)));
            area=retainSeedSupportedComponents(mask,seeds);
        }
        if(area==0)throw runtime_error("No foreground region found. The border background may not represent this image.");

        // Fill enclosed lens/interior holes for a whole-object silhouette, but keep external contours only.
        vector<vector<Point>> contours;findContours(mask.clone(),contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
        Mat silhouette=Mat::zeros(mask.size(),CV_8U);drawContours(silhouette,contours,-1,Scalar(255),FILLED);mask=silhouette;
        Mat sources=image.clone();for(Point p:seeds)circle(sources,p,2,Scalar(0,0,255),FILLED);
        Mat pathMap(image.size(),CV_32F);
        for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x)pathMap.at<float>(y,x)=exp(-distances[pixelToNode(x,y,image.cols)]/pathTau);
        string prefix=outDir+"/";
        imwrite(prefix+"saliency_map.jpg",colorize(saliency));
        imwrite(prefix+"background_difference.jpg",colorize(backgroundEvidence));
        imwrite(prefix+"seed_color_affinity.jpg",colorize(colorAffinity));
        imwrite(prefix+"path_influence.jpg",colorize(pathMap));
        imwrite(prefix+"selected_sources.jpg",sources);
        imwrite(prefix+"broad_saliency.jpg",colorize(broadSaliency));
        imwrite(prefix+"subject_mask.png",mask);
        imwrite(prefix+"subject_overlay.jpg",makeOverlay(image,mask));
        cout<<"Final subject mask area: "<<countNonZero(mask)<<" px\n";
        cout<<"Saved saliency_map.jpg, background_difference.jpg, path_influence.jpg, selected_sources.jpg, subject_mask.png, subject_overlay.jpg to "<<outDir<<"\n";
        return 0;
    }catch(const exception&e){cerr<<"Error: "<<e.what()<<"\n";return 1;}
}

using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Microsoft.Win32;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
[assembly:System.Reflection.AssemblyTitle("ThinkFrame AI")]
[assembly:System.Reflection.AssemblyProduct("ThinkFrame AI")]
[assembly:System.Reflection.AssemblyVersion("1.1.0.0")]

sealed class Launcher : Form {
    const string Root=@"D:\project\New folder", Url="http://127.0.0.1:8000";
    const string Run=@"Software\Microsoft\Windows\CurrentVersion\Run", App="ThinkFrame AI";
    static readonly string Data=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),App);
    static EventWaitHandle activate;
    readonly JavaScriptSerializer json=new JavaScriptSerializer();
    readonly NotifyIcon tray=new NotifyIcon();
    readonly ToolStripMenuItem login=new ToolStripMenuItem("Start with Windows");
    readonly Label progress=new Label();
    readonly Button retry=new Button();
    readonly System.Windows.Forms.Timer pulse=new System.Windows.Forms.Timer{Interval=1000};
    readonly List<FileSystemWatcher> watchers=new List<FileSystemWatcher>();
    WebView2 web;
    string session;
    Process starter;
    int crashes, tick, failedProbes;
    DateTime nextStart=DateTime.MaxValue;
    bool waitingStorage;
    static bool StorageAvailable(){
        return File.Exists(@"E:\ThinkFrame-AI\venv\Scripts\python.exe") &&
               Directory.Exists(@"E:\ThinkFrame-AI\HuggingFace\models");
    }
    bool starting, quitting, ready, settings, background, restarting, frontend, backend;
    DateTime changed, healthySince;
    public class Prefs {
        public bool minimize=false, trayPreferenceSet=false, keep=true, open=false, startup=false, maximized=false;
        public int idle=0, x=-1, y=-1, w=1120, h=760;
    }
    Prefs pref=new Prefs();
    [STAThread] static void Main(string[] args) {
        bool first;
        using(var mutex=new Mutex(true,@"Local\ThinkFrameAI.TFA11",out first))
        using(activate=new EventWaitHandle(false,EventResetMode.AutoReset,@"Local\ThinkFrameAI.Show")) {
            if(!first){ activate.Set(); return; }
            // Keep the executable and Shell shortcuts on the same implicit taskbar identity.
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            try {
                Directory.CreateDirectory(Data);
                Application.Run(new Launcher(args.Contains("--login")));
            } catch(Exception ex){
                Log(ex);
                MessageBox.Show("ThinkFrame could not open. Check the desktop installation and WebView2 runtime.",App);
            }
        }
    }
    static void Log(Exception ex){
        try{ File.AppendAllText(Path.Combine(Data,"desktop.log"),DateTime.Now+" "+ex.GetType().Name+" "+ex.HResult+Environment.NewLine); }catch{}
    }
    static string Read(string path){
        try{return File.ReadAllText(path).Trim();}catch{return "";}
    }
    void Save(){
        try{File.WriteAllText(Path.Combine(Data,"desktop.json"),json.Serialize(pref));}catch(Exception e){Log(e);}
    }
    void ShowApp(){
        background=false; ShowInTaskbar=true; Show();
        if(WindowState==FormWindowState.Minimized)WindowState=pref.maximized?FormWindowState.Maximized:FormWindowState.Normal;
        Activate(); BringToFront();
    }


    Launcher(bool atLogin){
        try{pref=json.Deserialize<Prefs>(Read(Path.Combine(Data,"desktop.json")))??pref;}catch{}
        using(var key=Registry.CurrentUser.OpenSubKey(Run))
            pref.startup=key!=null && key.GetValue(App)!=null;
        // Older installations saved minimize=true even when nobody enabled it.
        // Keep the taskbar button unless tray minimization is explicitly chosen.
        if(!pref.trayPreferenceSet) pref.minimize=false;
        background=atLogin&&!pref.open;
        ShowInTaskbar=!background;
        Text=App; Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        StartPosition=FormStartPosition.CenterScreen;
        MinimumSize=new Size(320,400);
        Size=new Size(Math.Min(pref.w,Screen.PrimaryScreen.WorkingArea.Width),Math.Min(pref.h,Screen.PrimaryScreen.WorkingArea.Height));
        var box=new Rectangle(pref.x,pref.y,Width,Height);
        if(pref.x!=-1 && Screen.AllScreens.Any(s=>s.WorkingArea.Contains(new Rectangle(box.X,box.Y,180,45)))){
            StartPosition=FormStartPosition.Manual; Bounds=box;
        }
        if(pref.maximized) WindowState=FormWindowState.Maximized;
        if(background) WindowState=FormWindowState.Minimized;
        Font=new Font("Segoe UI",10);
        bool dark=Convert.ToInt32(Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize","AppsUseLightTheme",1))==0;
        BackColor=dark?Color.FromArgb(28,28,28):Color.White;
        ForeColor=dark?Color.WhiteSmoke:Color.FromArgb(38,42,40);
        var splash=new Panel{Size=new Size(410,306)};
        var logo=new PictureBox{Image=new Icon(Icon,64,64).ToBitmap(),SizeMode=PictureBoxSizeMode.Zoom,Bounds=new Rectangle(173,6,64,64)};
        var title=new Label{Text=App,Font=new Font("Segoe UI Semibold",21),TextAlign=ContentAlignment.MiddleCenter,Bounds=new Rectangle(0,75,410,46)};
        var subtitle=new Label{Text="TFA 1.1\nIntelligence that adapts to you.",TextAlign=ContentAlignment.MiddleCenter,Bounds=new Rectangle(0,124,410,52)};
        var bar=new ProgressBar{Style=ProgressBarStyle.Marquee,MarqueeAnimationSpeed=25,Bounds=new Rectangle(131,189,148,4)};
        progress.Bounds=new Rectangle(57,197,296,67);progress.TextAlign=ContentAlignment.MiddleCenter;
        retry.Text="Retry"; retry.Bounds=new Rectangle(155,265,100,35);retry.Visible=false;
        retry.Click+=(s,e)=>{crashes=0;Start();};
        retry.VisibleChanged+=(s,e)=>bar.Visible=!retry.Visible;
        splash.Controls.AddRange(new Control[]{logo,title,subtitle,bar,progress,retry});
        Controls.Add(splash);
        Resize+=(s,e)=>{if(WindowState==FormWindowState.Minimized && pref.minimize && Visible)Hide();};
        Resize+=(s,e)=>splash.Location=new Point((ClientSize.Width-410)/2,(ClientSize.Height-306)/2);
        var menu=new ContextMenuStrip();
        menu.Items.Add("Open ThinkFrame AI",null,(s,e)=>ShowApp());
        menu.Items.Add("Restart ThinkFrame AI",null,(s,e)=>Restart());
        menu.Items.Add("Settings",null,(s,e)=>{ShowApp();settings=true;Notify();});
        login.Checked=pref.startup;
        login.Click+=(s,e)=>SetLogin(!pref.startup);
        menu.Items.Add(login); menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Exit ThinkFrame AI",null,(s,e)=>ExitApp());
        tray.Text=App;tray.Icon=Icon;tray.ContextMenuStrip=menu;
        tray.DoubleClick+=(s,e)=>ShowApp();tray.Visible=true;
        pulse.Tick+=OnPulse;
        Shown+=(s,e)=>{
            splash.Location=new Point((ClientSize.Width-410)/2,(ClientSize.Height-306)/2);
            if(background)Hide();
            pulse.Start(); Start();
        };
        FormClosing+=ClosingWindow;
        FormClosed+=(s,e)=>{pulse.Stop();tray.Dispose();foreach(var w in watchers)w.Dispose();};
    }


    void ClosingWindow(object sender,FormClosingEventArgs e){
        if(WindowState!=FormWindowState.Minimized){
            var b=WindowState==FormWindowState.Normal?Bounds:RestoreBounds;
            pref.x=b.X;pref.y=b.Y;pref.w=b.Width;pref.h=b.Height;
            pref.maximized=WindowState==FormWindowState.Maximized;
        }
        Save();
        if(e.CloseReason==CloseReason.UserClosing && !quitting && pref.keep){
            e.Cancel=true; Hide(); return;
        }
        quitting=true; StopOwned();
    }
    void ExitApp(){quitting=true;Close();}
    void SetLogin(bool value){
        try{
            using(var k=Registry.CurrentUser.CreateSubKey(Run)){
                if(value)k.SetValue(App,"\""+Application.ExecutablePath+"\" --login");
                else k.DeleteValue(App,false);
            }
            pref.startup=login.Checked=value;Save();
        }catch(Exception ex){Log(ex);MessageBox.Show("Windows could not change the login setting.",App);}
        Notify();
    }
    static bool ConversationPath(string path){
        return System.Text.RegularExpressions.Regex.IsMatch(path,@"\A/c/[A-Za-z0-9_-]{1,128}\z");
    }
    static bool Local(string url){
        Uri u;return Uri.TryCreate(url,UriKind.Absolute,out u)&&u.GetLeftPart(UriPartial.Authority)==Url;
    }
    void External(string url){
        Uri u;
        if(Uri.TryCreate(url,UriKind.Absolute,out u)&&(u.Scheme=="https"||u.Scheme=="http"))
            try{Process.Start(new ProcessStartInfo(u.AbsoluteUri){UseShellExecute=true});}catch(Exception e){Log(e);}
    }
    void Notify(){
        if(!ready||web==null||web.CoreWebView2==null||!Local(web.CoreWebView2.Source))return;
        web.CoreWebView2.PostWebMessageAsJson(json.Serialize(new {kind="desktop",prefs=pref,show=settings,
            version="TFA 1.1",managed=Owned(),pending=backend||restarting}));
        settings=false;
    }
    async void Message(object sender,CoreWebView2WebMessageReceivedEventArgs e){
        if(!ready||!Local(e.Source))return;
        try{
            string msg=e.TryGetWebMessageAsString();
            switch(msg){
                case "desktop:startup":SetLogin(!pref.startup);return;
                case "desktop:minimize":pref.trayPreferenceSet=true;pref.minimize=!pref.minimize;break;
                case "desktop:keep":pref.keep=!pref.keep;break;
                case "desktop:open":pref.open=!pref.open;break;
                case "desktop:restart":Restart();return;
                case "desktop:status":
                    bool ok=await Task.Run((Func<bool>)Healthy);
                    if(ready)web.CoreWebView2.PostWebMessageAsJson(json.Serialize(new{kind="health",ok=ok}));return;
                case "desktop:get":break;
                default:
                    int n;
                    if(!msg.StartsWith("desktop:idle:")||!int.TryParse(msg.Substring(13),out n)||!new[]{0,5,15,30,60}.Contains(n))return;
                    pref.idle=n; WriteIdle(); break;
            }
            Save();Notify();
        }catch(Exception ex){Log(ex);}
    }
    async Task InitView(){
        if(web!=null&&web.CoreWebView2!=null)return;
        if(web!=null)web.Dispose();
        web=new WebView2{Dock=DockStyle.Fill,Visible=false,DefaultBackgroundColor=BackColor};
        Controls.Add(web);web.BringToFront();
        var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(Data,"WebView2"));
        await web.EnsureCoreWebView2Async(env);
        var view=web;
        var core=view.CoreWebView2;
        core.Settings.AreDevToolsEnabled=false;
        core.Settings.AreBrowserAcceleratorKeysEnabled=false;
        core.Settings.IsStatusBarEnabled=false;
        core.WebMessageReceived+=Message;
        core.SourceChanged+=(s,e)=>{
            if(view!=web||quitting||!Local(core.Source))return;
            string path=new Uri(core.Source).AbsolutePath;
            if(path=="/"||ConversationPath(path)){
                try{File.WriteAllText(Path.Combine(Data,"resume-path"),path);}catch(Exception ex){Log(ex);}
            }
        };
        core.NavigationStarting+=(s,e)=>{
            if(!Local(e.Uri)){e.Cancel=true;if(e.IsUserInitiated)External(e.Uri);}
        };
        core.NewWindowRequested+=(s,e)=>{e.Handled=true;if(e.IsUserInitiated)External(e.Uri);};


        core.NavigationCompleted+=(s,e)=>{
            if(quitting||view!=web)return;
            navigationLimit=DateTime.MaxValue;
            if(!e.IsSuccess){
                if(e.WebErrorStatus!=CoreWebView2WebErrorStatus.OperationCanceled)
                    Fail("Could not open the local application. Check its status and retry.");
                return;
            }
            if(!Local(core.Source))return;
            ready=true;web.Visible=true;web.BringToFront();Notify();
            healthySince=DateTime.UtcNow;
        };
        core.ProcessFailed+=(s,e)=>{
            if(e.ProcessFailedKind==CoreWebView2ProcessFailedKind.RenderProcessExited ||
               e.ProcessFailedKind==CoreWebView2ProcessFailedKind.BrowserProcessExited){
                if(!quitting)BeginInvoke((Action)(()=>{
                    if(quitting||view!=web)return;
                    web=null;view.Dispose();ready=false;
                    navigationLimit=DateTime.MaxValue;
                    if(starting||restarting)Fail("The window closed unexpectedly. Reopening ThinkFrame.");
                    else Recover();
                }));
            }
        };
    }
    DateTime navigationLimit=DateTime.MaxValue;
    Task viewSetup;
    bool Healthy(){
        try{
            var r=(HttpWebRequest)WebRequest.Create(Url+"/api/health");
            r.Proxy=null;r.Timeout=4000;r.ReadWriteTimeout=4000;r.AllowAutoRedirect=false;
            using(var res=r.GetResponse())
            using(var sr=new StreamReader(res.GetResponseStream())){
                var h=new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(sr.ReadToEnd());
                return (string)h["status"]=="ok" && (int)h["generation_contract"]==2 && h.ContainsKey("runtime_id");
            }
        }catch{return false;}
    }
    string FileIn(string name){return Path.Combine(session,name);}
    bool Owned(){return session!=null && File.Exists(FileIn("pid"))&&!File.Exists(FileIn("ended"));}
    bool Alive(){
        if(!Owned())return false;
        int id;if(!int.TryParse(Read(FileIn("pid")),out id)||id<=0||id==Process.GetCurrentProcess().Id)return false;
        try{
            using(var p=Process.GetProcessById(id))
                return !p.HasExited && p.ProcessName.StartsWith("python",StringComparison.OrdinalIgnoreCase) && p.StartTime.ToUniversalTime()<=File.GetLastWriteTimeUtc(FileIn("pid")).AddSeconds(1);
        }catch(ArgumentException){return false;}catch(InvalidOperationException){return false;}
    }
    void WriteIdle(){if(session!=null)File.WriteAllText(FileIn("idle"),pref.idle.ToString());}
    void StopOwned(){
        if(session!=null)try{File.WriteAllText(FileIn("stop"),"1");}catch(Exception e){Log(e);}
    }
    void Fail(string why){
        ready=false;
        if(!quitting && crashes<3) nextStart=DateTime.UtcNow.AddSeconds(5*Math.Pow(2,crashes));
        if(web!=null)web.Visible=false;
        progress.Text=why;retry.Visible=true;
        if(!Visible)tray.ShowBalloonTip(4500,App,why,ToolTipIcon.Warning);
    }
    async void Start(){
        if(starting||quitting)return;
        nextStart=DateTime.MaxValue;
        starting=true;retry.Visible=false;
        try{
            progress.Text="Opening ThinkFrame…";
            if(!File.Exists(Path.Combine(Root,"Start-Local.ps1"))){Fail("The ThinkFrame project folder is missing.");return;}
            if(viewSetup==null||viewSetup.IsCompleted)viewSetup=InitView();
            if(await Task.WhenAny(viewSetup,Task.Delay(15000))!=viewSetup){
                Fail("The desktop window is taking too long to open. Retry or check WebView2.");return;
            }
            await viewSetup;
            if(quitting)return;
            if(session==null){
                Guid previous;
                if(Guid.TryParseExact(Read(Path.Combine(Data,"last-session")),"N",out previous)){
                    string old=Path.Combine(Data,"Sessions",previous.ToString("N"));
                    if(File.Exists(Path.Combine(old,"pid"))){
                        session=old;
                        if(Alive() && !File.Exists(FileIn("stop"))){
                            File.SetLastWriteTimeUtc(FileIn("lease"),DateTime.UtcNow);
                            WriteIdle();
                            // Reattach to an orphan after a desktop crash. Recheck for edits before reuse.
                            if(File.GetLastWriteTimeUtc(FileIn("pid")) < Directory.GetFiles(Path.Combine(Root,"ai_app"),"*.py",SearchOption.AllDirectories).Select(file=>File.GetLastWriteTimeUtc(file)).Max())
                                backend=true;
                        }
                    }
                }
            }
            if(Alive()&&File.Exists(FileIn("stop"))){
                progress.Text="Closing the previous session...";
                // A draining host rejects new work. An active response may still
                // be viewed until its owner closes admission.
                if(Read(FileIn("state"))=="busy" && await Task.Run((Func<bool>)Healthy)){
                    backend=true;changed=DateTime.UtcNow;
                }else{
                    for(int i=0;i<80&&Alive()&&!quitting;i++)await Task.Delay(500);
                    if(quitting)return;
                    if(Alive()){
                        nextStart=DateTime.MaxValue;crashes=3;
                        Fail("Previous session still running. Retry when it closes.");
                        return;
                    }
                }
            }
            if(!Alive()){
                if(!StorageAvailable() && !await Task.Run((Func<bool>)Healthy)){
                    waitingStorage=true;
                    Fail("Reconnect the drive containing ThinkFrame. Startup will resume automatically.");
                    return;
                }
                waitingStorage=false;
                if(session!=null)StopOwned();
                string id=Guid.NewGuid().ToString("N");
                session=Path.Combine(Data,"Sessions",id);
                Directory.CreateDirectory(session);WriteIdle();
                File.WriteAllText(FileIn("lease"),"1");
                File.WriteAllText(Path.Combine(Data,"last-session"),id);
                var info=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,@"WindowsPowerShell\v1.0\powershell.exe"),
                    "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \""+Root+@"\Start-Local.ps1"" -SkipBrowser -NonInteractive -DesktopSession "+id);
                info.WindowStyle=ProcessWindowStyle.Hidden;
                info.UseShellExecute=false; info.CreateNoWindow=true; info.WorkingDirectory=Root;
                info.RedirectStandardOutput=true; info.RedirectStandardError=true;
                starter=new Process{StartInfo=info};
                string status="Checking local services…";
                starter.OutputDataReceived+=(s,e)=>{
                    string line=e.Data??"";
                    if(line.Contains("Launching FastAPI"))status="Starting local AI…";
                    if(line.Contains("Another build")||line.Contains("predates"))status="A different version is running. Close that backend after saving your work, then retry.";
                };


                starter.Start();starter.BeginOutputReadLine();starter.BeginErrorReadLine();
                for(int i=0;i<180&&!starter.HasExited&&!quitting;i++){
                    progress.Text=status;await Task.Delay(500);
                }
                if(quitting)return;
                if(!starter.HasExited){
                    StopOwned(); Fail("Startup timed out. Check PostgreSQL and retry.");return;
                }
                // Redirected child handles may remain open in a backend. Never block the UI on pipe EOF.
                int code=starter.ExitCode;
                starter.Dispose();starter=null;
                if(code!=0&&!Alive()){
                    Fail(status.StartsWith("A different")?status:"Unable to start. Check PostgreSQL, Python and whether another app is using port 8000.");
                    return;
                }
            }
            progress.Text="Connecting…";
            if(!await Task.Run((Func<bool>)Healthy)){
                if(Alive() && Read(FileIn("state"))=="ready" && ++failedProbes>=2)
                    StopOwned();
                Fail("The local service is not responding. Retry to reconnect.");return;
            }
            if(quitting)return;
            failedProbes=0;
            if(watchers.Count==0){
                Watch(Path.Combine(Root,"ai_app"),true);
                Watch(Path.Combine(Root,"web"),false);
                Watch(Root,true);
            }
            var core=web.CoreWebView2;
            navigationLimit=DateTime.UtcNow.AddSeconds(30);
            if(Local(core.Source))core.Reload();
            else{
                string resume=Read(Path.Combine(Data,"resume-path"));
                core.Navigate(Url+(ConversationPath(resume)?resume:"/"));
            }
        }catch(WebView2RuntimeNotFoundException){Fail("Install Microsoft Edge WebView2 Runtime to open ThinkFrame.");}
        catch(Exception ex){Log(ex);Fail("Unable to open ThinkFrame. Check the desktop installation.");}
        finally{starting=false;}
    }
    void Watch(string folder,bool server){
        var w=new FileSystemWatcher(folder){IncludeSubdirectories=folder!=Root,SynchronizingObject=this};
        FileSystemEventHandler change=(s,e)=>{
            string ext=Path.GetExtension(e.FullPath).ToLowerInvariant();
            if(folder==Root ? (e.Name!=".env.local"&&e.Name!="Start-Local.ps1") :
               server ? ext!=".py" : !new[]{".js",".html",".css"}.Contains(ext))return;
            changed=DateTime.UtcNow;
            if(server)backend=true;else frontend=true;
        };
        w.Changed+=change;w.Created+=change;w.Deleted+=change;w.Renamed+=(s,e)=>change(s,e);
        w.EnableRaisingEvents=true;watchers.Add(w);
    }
    void Restart(){
        if(restarting||starting)return;
        if(!ready){Start();return;}
        backend=true;changed=DateTime.MinValue;Notify();
    }
    async Task ApplyChanges(){
        if(restarting||starting||!ready)return;
        restarting=true;
        try{
            if(Alive()&&Read(FileIn("state"))=="busy")return;
            if(await web.CoreWebView2.ExecuteScriptAsync("window.tfaCanReload && window.tfaCanReload()")!="true")return;
            if(quitting)return;
            bool restart=backend;
            frontend=backend=false;
            if(restart&&!Owned()){
                bool canTakeover=false;
                try{
                    string gs=new WebClient().DownloadString(Url+"/api/generation-state");
                    canTakeover=gs.Contains("\"request_id\":null")||gs.Contains("\"request_id\": null");
                }catch{canTakeover=true;}
                string stopScript=Path.Combine(Root,"Stop-Local.ps1");
                if(canTakeover && File.Exists(stopScript)){
                    var stopInfo=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,@"WindowsPowerShell\v1.0\powershell.exe"),
                        "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \""+stopScript+"\""){
                        WindowStyle=ProcessWindowStyle.Hidden,UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=Root
                    };
                    using(var sp=Process.Start(stopInfo)){if(sp!=null)sp.WaitForExit(15000);}
                    for(int i=0;i<20&&Healthy()&&!quitting;i++)await Task.Delay(300);
                    if(!quitting && !Healthy()){
                        ready=false; restarting=false; Start(); return;
                    }
                }
                tray.ShowBalloonTip(6000,App,"The backend is busy with an active response. Restart when idle to load backend changes.",ToolTipIcon.Info);
            }
            if(restart&&Owned()){
                StopOwned();
                for(int i=0;i<120&&Alive()&&!quitting;i++)await Task.Delay(500);
                if(quitting)return;
                if(Alive()){Fail("The previous session is still closing. Retry when ready.");return;}
                ready=false; restarting=false; Start();
            }else web.CoreWebView2.Reload();
        }finally{restarting=false;}
    }


    async void Recover(){
        if(starting||restarting||quitting)return;
        ready=false;
        if(++crashes>3){Fail("Automatic recovery paused. Retry when the local service is available.");return;}
        restarting=true;
        try{await Task.Delay(1500*crashes);}finally{restarting=false;}
        Start();
    }
    bool polling;
    async void OnPulse(object sender,EventArgs e){
        try{
            if(activate.WaitOne(0))ShowApp();
            if(++tick%10==0 && session!=null && !File.Exists(FileIn("stop")) && File.Exists(FileIn("lease")))File.SetLastWriteTimeUtc(FileIn("lease"),DateTime.UtcNow);
            if(quitting||starting||restarting||polling)return;
            if(!ready){
                if(DateTime.UtcNow>=navigationLimit){
                    navigationLimit=DateTime.MaxValue;
                    Fail("The chat window did not load. Retry to reconnect.");return;
                }
                if(crashes>=3 && session!=null && File.Exists(FileIn("stop")) && !Alive()){
                    session=null;crashes=0;Start();return;
                }
                if(waitingStorage){
                    if(tick%20==0 && StorageAvailable()){
                        waitingStorage=false;crashes=0;Start();
                    }
                    return;
                }
                if(DateTime.UtcNow>=nextStart){
                    nextStart=DateTime.MaxValue;
                    Recover();
                }
                return;
            }
            if((DateTime.UtcNow-healthySince).TotalMinutes>10)crashes=0;
            if((Owned()&&(!Alive()||Read(FileIn("state"))=="draining")) || (session!=null&&File.Exists(FileIn("ended")))){
                Recover();return;
            }
            if((backend||frontend)&&(DateTime.UtcNow-changed).TotalSeconds>=2){
                await ApplyChanges();return;
            }
            if(tick%30==0){
                polling=true;
                try{
                    bool ok=await Task.Run((Func<bool>)Healthy);
                    if(quitting||starting||restarting)return;
                    if(ok){failedProbes=0;return;}
                    if(++failedProbes<3)return;
                    if(Owned()){
                        if(Read(FileIn("state"))!="ready")return;
                        // The owner drains at an idle boundary. Never kill a PID on a failed HTTP probe.
                        if(await web.CoreWebView2.ExecuteScriptAsync("window.tfaCanReload && window.tfaCanReload()")!="true")return;
                        if(quitting)return;
                        StopOwned();
                    }
                    failedProbes=0;
                    Recover();
                }finally{polling=false;}
            }
        }catch(Exception ex){Log(ex);}
    }
}

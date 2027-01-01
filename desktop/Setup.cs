using System;
using System.IO;
using System.Windows.Forms;
using System.Drawing;
using System.Diagnostics;
using System.Threading;
using Microsoft.Win32;
using System.Reflection;
[assembly:AssemblyTitle("ThinkFrame AI Setup")]
[assembly:AssemblyVersion("1.1.0.0")]

sealed class Setup : Form {
    const string NameAI="ThinkFrame AI", Exe="ThinkFrame AI.exe", SetupName="ThinkFrame-AI-Setup.exe";
    const string UninstallKey=@"Software\Microsoft\Windows\CurrentVersion\Uninstall\ThinkFrameAI";
    const string LoginKey=@"Software\Microsoft\Windows\CurrentVersion\Run";
    static readonly string Target=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs",NameAI);
    static readonly string[] Files={Exe,"Microsoft.Web.WebView2.Core.dll","Microsoft.Web.WebView2.WinForms.dll","WebView2Loader.dll","LICENSE.txt","NOTICE.txt"};
    static readonly string Desktop=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),NameAI+".lnk");
    static readonly string StartLink=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs),NameAI+".lnk");
    static readonly string AppFile=Path.Combine(Target,Exe);
    static readonly string Uninstaller=Path.Combine(Target,SetupName);
    readonly CheckBox shortcut=new CheckBox{Text="Create a desktop shortcut",Checked=true,AutoSize=true,Location=new Point(32,204)};
    readonly Button action=new Button{Bounds=new Rectangle(300,267,110,36)};
    readonly Button cancel=new Button{Bounds=new Rectangle(420,267,100,36),Text="Cancel"};
    bool remove;

    [STAThread] static int Main(string[] args){
        Application.EnableVisualStyles();
        try{
            if(Array.IndexOf(args,"/install")>=0){Install(true);return 0;}
            Application.Run(new Setup(Array.IndexOf(args,"/uninstall")>=0));
            return 0;
        }catch(Exception ex){Console.Error.WriteLine(ex.Message);return 1;}
    }
    static void CheckClosed(){
        Mutex active;
        if(Mutex.TryOpenExisting(@"Local\ThinkFrameAI.TFA11",out active)){
            active.Dispose();throw new InvalidOperationException("Choose Exit ThinkFrame AI in the tray, then try again.");
        }
    }
    static void Link(string file,bool create){
        if(!create&&!File.Exists(file))return;
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link=shell.CreateShortcut(file);
        if(File.Exists(file)&&!String.Equals((string)link.TargetPath,AppFile,StringComparison.OrdinalIgnoreCase)){
            if(create)throw new IOException("A different shortcut already exists at "+file);
            return;
        }
        if(!create){File.Delete(file);return;}
        link.TargetPath=AppFile;link.WorkingDirectory=Target;link.IconLocation=AppFile+",0";
        link.Description="ThinkFrame AI · TFA 1.1";link.Save();
    }
    static void Install(bool desktop){
        CheckClosed();
        if(!File.Exists(@"D:\project\New folder\Start-Local.ps1")||!File.Exists(@"E:\ThinkFrame-AI\venv\Scripts\python.exe"))
            throw new IOException("This desktop package requires the existing ThinkFrame checkout and Python environment.");
        Directory.CreateDirectory(Target);
        string stage=Path.Combine(Target,Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(stage);
        var assembly=Assembly.GetExecutingAssembly();
        foreach(string file in Files)
            using(var input=assembly.GetManifestResourceStream(file))
            using(var output=File.Create(Path.Combine(stage,file)))input.CopyTo(output);


        var payload=new System.Collections.Generic.List<string>(Files);
        if(!String.Equals(Application.ExecutablePath,Uninstaller,StringComparison.OrdinalIgnoreCase)){
            File.Copy(Application.ExecutablePath,Path.Combine(stage,SetupName));
            payload.Add(SetupName);
        }
        var moved=new System.Collections.Generic.Stack<string>();
        try{
            foreach(var file in payload){
                string destination=Path.Combine(Target,file);
                if(File.Exists(destination))File.Replace(Path.Combine(stage,file),destination,Path.Combine(stage,file+".old"));
                else File.Move(Path.Combine(stage,file),destination);
                moved.Push(file);
            }
            Link(StartLink,true);
            if(desktop)Link(Desktop,true);
            using(var key=Registry.CurrentUser.CreateSubKey(UninstallKey)){
                key.SetValue("DisplayName",NameAI);
                key.SetValue("DisplayIcon",AppFile);
                key.SetValue("InstallLocation",Target);
                key.SetValue("DisplayVersion","1.1.0");
                key.SetValue("Publisher","ThinkFrame AI");
                key.SetValue("UninstallString","\""+Uninstaller+"\" /uninstall");
                key.SetValue("NoModify",1);key.SetValue("NoRepair",1);
            }
        }catch{
            foreach(string file in moved){
                string old=Path.Combine(stage,file+".old");
                if(File.Exists(old))File.Replace(old,Path.Combine(Target,file),null);
                else File.Delete(Path.Combine(Target,file));
            }
            throw;
        }finally{
            foreach(var file in payload){
                File.Delete(Path.Combine(stage,file));
                File.Delete(Path.Combine(stage,file+".old"));
            }
            Directory.Delete(stage);
        }
    }
    static void Remove(){
        CheckClosed();
        Link(StartLink,false);Link(Desktop,false);
        using(var key=Registry.CurrentUser.OpenSubKey(LoginKey,true)){
            if(key!=null && (string)key.GetValue(NameAI)=="\""+AppFile+"\" --login")key.DeleteValue(NameAI,false);
        }
        foreach(var file in Files)File.Delete(Path.Combine(Target,file));
        if(String.Equals(Application.ExecutablePath,Uninstaller,StringComparison.OrdinalIgnoreCase))
            File.Move(Uninstaller,Path.Combine(Path.GetTempPath(),"ThinkFrame-Removed-"+Guid.NewGuid().ToString("N")+".exe"));
        else File.Delete(Uninstaller);
        Registry.CurrentUser.DeleteSubKey(UninstallKey,false);
        if(Directory.Exists(Target)&&Directory.GetFileSystemEntries(Target).Length==0)Directory.Delete(Target);
    }
    Setup(bool uninstall){
        remove=uninstall;
        Font=new Font("Segoe UI",10);BackColor=Color.White;
        Text="ThinkFrame AI Setup";ClientSize=new Size(552,326);StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.FixedDialog;MaximizeBox=false;
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Controls.Add(new PictureBox{Image=Icon.ToBitmap(),Bounds=new Rectangle(32,30,40,40),SizeMode=PictureBoxSizeMode.Zoom});
        var heading=new Label{Text=remove?"Remove ThinkFrame AI?":"ThinkFrame AI   /   TFA 1.1",Font=new Font("Segoe UI Semibold",17),Bounds=new Rectangle(84,30,440,44)};
        var body=new Label{Bounds=new Rectangle(32,93,485,110),Text=remove?
            "Remove the desktop app and shortcuts. Your project, models, settings and conversations will stay on this computer.":
            "Install the Windows desktop app for your existing local ThinkFrame project. Microsoft Edge WebView2 is required.\n\n"+Target};


        shortcut.Visible=!remove;
        action.Text=remove?"Uninstall":File.Exists(AppFile)?"Upgrade":"Install";
        cancel.Click+=(s,e)=>Close();
        bool done=false;
        action.Click+=(s,e)=>{
            try{
                if(done){if(!remove&&shortcut.Checked)Process.Start(AppFile); Close();return;}
                if(remove)Remove();else Install(shortcut.Checked);
                done=true;
                heading.Text=remove?"ThinkFrame AI removed":"ThinkFrame AI is ready";
                body.Text=remove?"Your existing data is preserved.":"Find ThinkFrame AI in Start. Right-click the app to pin it to your taskbar.";
                shortcut.Text="Open ThinkFrame AI";shortcut.Checked=true;
                action.Text="Finish";cancel.Visible=false;
            }catch(Exception ex){MessageBox.Show(this,ex.Message,Text,MessageBoxButtons.OK,MessageBoxIcon.Warning);}
        };
        Controls.AddRange(new Control[]{heading,body,shortcut,action,cancel});
        AcceptButton=action;CancelButton=cancel;
    }
}

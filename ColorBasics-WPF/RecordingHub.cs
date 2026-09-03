using Microsoft.AspNet.SignalR;
using Owin;

namespace Microsoft.Samples.Kinect.ColorBasics
{
    public class Startup
    {
        public void Configuration(IAppBuilder app)
        {
            app.MapSignalR();
        }
    }

    public class RecordingHub : Hub
    {
        public void StartRecording()
        {
            MainWindow.Instance.BeginRecordingFromRemote();
        }

        public void StopRecording()
        {
            MainWindow.Instance.EndRecordingFromRemote();
        }
    }
}

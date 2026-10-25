using Microsoft.AspNet.SignalR;
using Microsoft.AspNet.SignalR.Client;
using Owin;
using System.Net;

List<HubConnection> connections = new List<HubConnection>();
List<IHubProxy> hubs = new List<IHubProxy>();

while (true)
{
    Console.WriteLine("Input IP Address, or 'stop' to finish");
    String ip_address = Console.ReadLine();

    if(ip_address != "stop")
    {
        var tmp_conn = new HubConnection("http://" + ip_address + "8081/");
        connections.Add(tmp_conn);
        hubs.Add(tmp_conn.CreateHubProxy("RecordingHub"));

    }
    else
    {
        break;
    }
}

for(int i = 0; i< connections.Count; i++)
{
    connections[i].Start().Wait();
}
Console.WriteLine("Connection established");

Console.WriteLine("Write 'start' to start recording");
string input = Console.ReadLine();

if (input == "start")
{
    for (int i = 0; i < hubs.Count; i++)
    {
        hubs[i].Invoke("StartRecording").Wait();
    }
}

Console.WriteLine("Write 'start' to start recording");
input = Console.ReadLine();
if (input == "start")
{
    for (int i = 0; i < hubs.Count; i++)
    {
        hubs[i].Invoke("StopRecording").Wait();
    }
}

for (int i = 0; i < connections.Count; i++)
{
    connections[i].Start();
}
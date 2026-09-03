using Microsoft.AspNet.SignalR;
using Microsoft.AspNet.SignalR.Client;
using Owin;
using System.Net;

var connection = new HubConnection("http://192.168.100.46:8080/");  
IHubProxy hubProxy = connection.CreateHubProxy("RecordingHub");
connection.Start().Wait();
Console.WriteLine("Connection established");

while (true)
{
    Console.WriteLine("Write 'start' to start recording");
    string input = Console.ReadLine();
    if (input == "start")
    {
        hubProxy.Invoke("StartRecording").Wait();
        break;
    }
}

while (true)
{
    Console.WriteLine("Write 'stop' to start recording");
    string input = Console.ReadLine();
    if (input == "stop")
    {
        hubProxy.Invoke("StopRecording").Wait();
        break;
    }
}

connection.Stop();